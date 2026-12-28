# -*- coding: utf-8 -*-
"""四区轮换 + M2 单槽异步优化器状态搬运对比基准（287M, 全参数 FP32/BF16, AdamW）：
rotate_opt（GPU 常驻优化器状态） vs rotate_opt_m2（非活跃 bank 优化器状态在 pinned CPU，M2 单槽异步 H2D/D2H）。
串行、单 GPU、每变体 warmup 10 步 + --seconds 计时；输出 perf_results/rotate_m2_bench.json。
"""
import argparse, gc, json, os, queue, statistics, sys, threading, time
from pathlib import Path
import numpy as np
import psutil
import torch

HOME = Path(r"."); sys.path.insert(0, str(HOME))
from bench_pretrain_287m import make_batch, prefetch_thread, bank_map, PowerSampler, gpu_shared_mb, BASE, DATA, OUT
from model_v2 import ModelConfig, TrinityLM


def build_banks(model):
    banks = bank_map(model, 4); rich = []
    for b in banks:
        off = 0; ents = []
        for n, p in b: ents.append((n, p, off, p.numel())); off += p.numel()
        rich.append({"entries": ents, "numel": off})
    return rich


def run_variant(name, cfgd, data, args, device):
    m2 = name.endswith("m2")
    ck = torch.load(args.base, map_location="cpu", weights_only=False)
    model = TrinityLM(ModelConfig(**cfgd)).to(device, dtype=torch.float32); model.load_state_dict(ck["model_fp32"], strict=True); del ck
    model.train(); named = list(model.named_parameters())
    decay = [p for n, p in named if p.ndim >= 2 and "embed" not in n]; nod = [p for n, p in named if not (p.ndim >= 2 and "embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    banks = build_banks(model); names_by_bank = [set(n for n, _, _, _ in b["entries"]) for b in banks]
    max_numel = max(b["numel"] for b in banks)
    r = np.random.default_rng(args.seed + 111); plan = []
    while len(plan) < 20000:
        for b in r.permutation(4): plan += [int(b)] * max(1, int(args.rotate_every))
    plan = plan[:20000]
    q = queue.Queue(maxsize=3); threading.Thread(target=prefetch_thread, args=(data, np.random.default_rng(args.seed), args.seq, args.batch, args.accum, q), daemon=True).start()
    # M2 state
    pinned = False
    if m2:
        try:
            store_m = [torch.zeros(b["numel"], dtype=torch.float32).pin_memory() for b in banks]
            store_v = [torch.zeros(b["numel"], dtype=torch.float32).pin_memory() for b in banks]; pinned = True
        except Exception as e:
            print("pin_memory failed, fallback pageable:", repr(e)[:100], flush=True)
            store_m = [torch.zeros(b["numel"], dtype=torch.float32) for b in banks]
            store_v = [torch.zeros(b["numel"], dtype=torch.float32) for b in banks]
        slot_m = torch.empty(max_numel, dtype=torch.float32, device=device); slot_v = torch.empty(max_numel, dtype=torch.float32, device=device)
        step_t = {n: torch.zeros((), dtype=torch.float32, device=device) for n, _ in named}
        copy_stream = torch.cuda.Stream(); slot_bank = None; slot_dirty = False; update_event = None; ready_event = None
        bstep = [0, 0, 0, 0]; bytes_h2d = 0; bytes_d2h = 0

        def inject(bi):
            for n, p, off, num in banks[bi]["entries"]:
                step_t[n].fill_(float(bstep[bi]))
                opt.state[p] = {"step": step_t[n], "exp_avg": slot_m[off:off + num].view(p.shape), "exp_avg_sq": slot_v[off:off + num].view(p.shape)}
        def clear_state(bi):
            for n, p, off, num in banks[bi]["entries"]: opt.state.pop(p, None)
        def load_h2d(bi):
            nonlocal bytes_h2d
            nn = banks[bi]["numel"]; slot_m[:nn].copy_(store_m[bi], non_blocking=True); slot_v[:nn].copy_(store_v[bi], non_blocking=True); bytes_h2d += nn * 8
        def store_d2h(bi):
            nonlocal bytes_d2h
            nn = banks[bi]["numel"]; store_m[bi].copy_(slot_m[:nn], non_blocking=True); store_v[bi].copy_(slot_v[:nn], non_blocking=True); bytes_d2h += nn * 8

    pwr = None; proc = psutil.Process(); cpu_samples = []; steps = 0; tokens = 0; timed = False; t0 = None
    step_dts = []; wait_ms_list = []; copy_ms_list = []
    torch.cuda.synchronize()
    while True:
        step_idx = steps
        bi = plan[step_idx % len(plan)]
        step_t0 = time.perf_counter(); copy_ev0 = None
        if m2:
            need_wait = False
            if bi != slot_bank:
                with torch.cuda.stream(copy_stream):
                    ce0 = torch.cuda.Event(enable_timing=True); ce0.record(); copy_ev0 = ce0
                    if slot_bank is not None and slot_dirty:
                        copy_stream.wait_event(update_event); store_d2h(slot_bank)
                    load_h2d(bi); ready_event = torch.cuda.Event(enable_timing=True); ready_event.record()
                slot_bank = bi; slot_dirty = False; need_wait = True
    # capture start of step for timing
        batches = q.get()
        opt.zero_grad(set_to_none=True)
        active = names_by_bank[bi]
        for n, p in named: p.requires_grad_(n in active)
        for x, y in batches:
            x = x.to(device); y = y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, targets=y, loss_only=True, loss_normalizer=float(x.numel()))
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for n, p in named if p.requires_grad and p.grad is not None], 1.0)
        wait_ms = 0.0
        if m2:
            if need_wait:
                pre_w = torch.cuda.Event(enable_timing=True); pre_w.record()
                torch.cuda.current_stream().wait_event(ready_event)
                post_w = torch.cuda.Event(enable_timing=True); post_w.record()
            inject(bi); opt.step(); clear_state(bi); bstep[bi] += 1; slot_dirty = True; update_event = torch.cuda.Event(); update_event.record()
        else:
            pre_w = post_w = None
            opt.step()
        torch.cuda.current_stream().synchronize()
        if m2 and pre_w is not None:
            wait_ms = pre_w.elapsed_time(post_w)
            if timed: wait_ms_list.append(wait_ms)
        if m2 and copy_ev0 is not None:
            copy_ms_list.append(copy_ev0.elapsed_time(ready_event))
        dt_step = time.perf_counter() - step_t0
        if timed: step_dts.append(dt_step)
        steps += 1
        if (not timed) and args.warmup > 0 and step_idx + 1 == args.warmup:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); pwr = PowerSampler(); pwr.start(); t0 = time.perf_counter(); tokens = 0; timed = True; steps = 0
            continue
        if timed:
            tokens += args.batch * args.accum * args.seq
            if steps % 10 == 0: cpu_samples.append(proc.cpu_percent(None))
            if steps % 100 == 0:
                print(f"[{name}] step={steps} t={time.perf_counter()-t0:.0f}s last_step_tok_s={4096/max(1e-6,dt_step):.0f} wait_last_ms={wait_ms:.1f} alloc={torch.cuda.memory_allocated()/1024**2:.0f}MB", flush=True)
            if time.perf_counter() - t0 >= args.seconds: break
        elif args.warmup == 0:
            if not timed: timed = True; t0 = time.perf_counter(); pwr = PowerSampler(); pwr.start()
    torch.cuda.synchronize(); wall = time.perf_counter() - t0; pwr.finish()
    if m2 and slot_bank is not None and slot_dirty:
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(update_event); store_d2h(slot_bank)
        torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2; peak_res = torch.cuda.max_memory_reserved() / 1024 ** 2
    shared = gpu_shared_mb(os.getpid()); avg_power = round(statistics.mean(pwr.draws), 1) if pwr.draws else None
    cpu_avg = round(statistics.mean(cpu_samples), 1) if cpu_samples else None; tok_s = tokens / wall
    stps = [4096 / max(1e-6, x) for x in step_dts]
    def pct(v, p):
        return round(float(np.percentile(v, p)), 1) if v else None
    nv_peak_mem = max([m[3] for m in pwr.meta if len(m) > 3 and m[3] is not None], default=None) if pwr.meta else None
    res = {"variant": name, "seconds_target": args.seconds, "wall_s": round(wall, 2), "steps": steps, "tokens": tokens, "tok_s_wall": round(tok_s, 1),
           "tok_s_step_p50": pct(stps, 50), "tok_s_step_p95": pct(stps, 95), "step_ms_p50": round(float(np.percentile(step_dts, 50)) * 1000, 1) if step_dts else None,
           "step_ms_p95": round(float(np.percentile(step_dts, 95)) * 1000, 1) if step_dts else None,
           "pcie_wait_ms_total": round(sum(wait_ms_list), 1) if wait_ms_list else None, "pcie_wait_ms_p95": pct(wait_ms_list, 95),
           "pcie_copy_ms_total": round(sum(copy_ms_list), 1) if copy_ms_list else None, "nv_peak_mem_mb": nv_peak_mem,
           "peak_alloc_mb": round(peak_alloc, 1), "peak_reserved_mb": round(peak_res, 1), "shared_gpu_mb": shared, "cpu_percent_avg": cpu_avg,
           "gpu_power_avg_w": avg_power, "joules_per_mtoken": round(avg_power * wall / (tokens / 1e6), 1) if avg_power else None,
           "m2_async": m2, "pinned": pinned if m2 else None,
           "pcie_bytes_h2d_MB": round(bytes_h2d / 1e6, 1) if m2 else None, "pcie_bytes_d2h_MB": round(bytes_d2h / 1e6, 1) if m2 else None}
    print("VARIANT DONE", json.dumps(res, ensure_ascii=False), flush=True)
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE)); ap.add_argument("--seconds", type=int, default=180)
    ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--variants", default="rotate_opt,rotate_opt_m2"); ap.add_argument("--rotate-every", type=int, default=1)
    ap.add_argument("--out", default=str(OUT.parent / "rotate_m2_bench.json"))
    args = ap.parse_args(); dev = torch.device("cuda")
    arrs = [np.fromfile(p, dtype=np.uint16) for p in sorted(DATA.glob("tokens_*.bin"))]; data = np.concatenate(arrs); del arrs
    ck = torch.load(args.base, map_location="cpu", weights_only=False); cfgd = ck["cfg"]; del ck
    res = []
    for v in args.variants.split(","):
        v = v.strip()
        if v: res.append(run_variant(v, cfgd, data, args, dev))
        Path(args.out).write_text(json.dumps({"seconds": args.seconds, "results": res, "note": "short benchmark; not quality equivalence"}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
