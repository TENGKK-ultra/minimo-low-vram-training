"""MINIMO Engine V0：M0-M4 单卡异步优化器状态卸载小规模验证（Python 参考实现）。

- 438M V3_B newinit + b4 4-block 原 plan/样本回放；FP32 主权重 + BF16 autocast；AdamW foreach=False
- M0: 全部 m/v 在 GPU；M1: 单槽同步写回/载入；M2: 单槽异步；M3: 双槽预取；M4: 选优 + 关闭 GC
- CPU 状态用 pinned 全量 m/v（3.507GB）以支持直接异步 H2D/D2H；报告 pinned RAM 成本
- 30 步预热 + 200 步计时；每步同步计时；flush 后与 M0 比对权重/m/v；限制 45 分钟预算
"""
from __future__ import annotations
import argparse, json, os, sys, time, gc, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r".")
ENG = Path(r".")
sys.path.insert(0, str(ROOT))
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from model_v2 import ModelConfig, TrinityLM
from model_v3 import split_ffn_inplace

INIT = ROOT / "checkpoints" / "minimo_v3_438m_newinit_init" / "model_init.pt"
B4_DIR = Path(r"data/runs/psa_rotfp32_20261225/RotFP32_b4")
DATA_DIR = Path(r"data/v4_30m_clean")
OUT = ENG / "results"; OUT.mkdir(parents=True, exist_ok=True)

def _safe_write(path: Path, txt: str):
    tmp = path.with_suffix(".tmp")
    try: tmp.write_text(txt, encoding="utf-8")
    except Exception: pass
    for _ in range(8):
        try: os.replace(tmp, path); return
        except PermissionError: time.sleep(0.05)
        except Exception: break
    try: path.write_text(txt, encoding="utf-8")
    except Exception: pass


def write_engine_status(mode, step, total_steps, loss, dt, state="training", extra=None, pid=None):
    pid = pid or os.getpid()
    project = f"MINIMO Engine V0 · {mode}"
    tok_s = round(4096 / max(1e-6, dt), 1) if dt else 0.0
    tgt = total_steps * 4096
    seen = step * 4096
    st = {"schema_version": 1, "pid": pid, "state": state, "project": project, "mode": mode,
          "step": step, "total_steps": total_steps, "loss": round(loss, 4) if loss is not None else None,
          "tok_s": tok_s, "lr": 3e-4, "val_loss": None, "tokens_seen": seen, "tokens_target": tgt,
          "size": "438M", "params": 438358016, "updated_at": time.time(),
          "eta_sec": int((total_steps - step) * max(1e-6, dt)) if state == "training" else 0}
    if extra: st.update(extra)
    txt = json.dumps(st, ensure_ascii=False)
    d = ROOT / "checkpoints" / f"engine_v0_{mode}"; d.mkdir(parents=True, exist_ok=True)
    _safe_write(d / "status.json", txt); _safe_write(ROOT / "perf_results" / "engine_v0_status.json", txt)



def bank_map(model, n_banks=4):
    nl = len(model.blocks)
    bounds = [round(i * nl / n_banks) for i in range(n_banks + 1)]
    layer_bank = {l: bi for bi in range(n_banks) for l in range(bounds[bi], bounds[bi + 1])}
    banks = [[] for _ in range(n_banks)]
    for n, p in model.named_parameters():
        if n == "embed.weight": bi = 0
        elif n == "norm.weight": bi = n_banks - 1
        elif n.startswith("blocks."): bi = layer_bank[int(n.split(".")[1])]
        else: bi = 0
        banks[bi].append((n, p))
    assert {id(p) for b in banks for _, p in b} == {id(p) for _, p in model.named_parameters()}
    # offsets in flat bank
    out = []
    for bi, b in enumerate(banks):
        off = 0; entries = []
        for n, p in b:
            # 不保留参数对象引用，避免调用方 del 临时模型后整份权重仍驻显存
            entries.append((n, None, off, p.numel())); off += p.numel()
        out.append({"bank": bi, "entries": entries, "numel": off})
    return out


def lr_at(i, lr, warmup, total, min_ratio):
    if i < warmup: return lr * (i + 1) / max(1, warmup)
    prog = min(1.0, (i - warmup) / max(1, total - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + np.cos(np.pi * prog)))


class FlatStateStore:
    """页锁定 CPU m/v（每 bank 一维扁平）；支持版本/step/hash（design interfaces.StateStore）。"""
    def __init__(self, banks, pin=True, device="cuda"):
        self.banks = banks
        self.cpu_m = []; self.cpu_v = []
        for b in banks:
            n = b["numel"]
            m = torch.zeros(n, dtype=torch.float32)
            v = torch.zeros(n, dtype=torch.float32)
            if pin:
                m = m.pin_memory(); v = v.pin_memory()
            self.cpu_m.append(m); self.cpu_v.append(v)
        self.bank_step = [0] * len(banks)
        self.layout_hash = str(hash((tuple(b["numel"] for b in banks), tuple(e[0] for b in banks for e in b["entries"]))))

    def reset(self):
        for m, v in zip(self.cpu_m, self.cpu_v): m.zero_(); v.zero_()
        self.bank_step = [0] * len(self.cpu_m)

    def flush_all(self):
        pass

    def bytes_total(self):
        return sum(m.numel() * 4 + v.numel() * 4 for m, v in zip(self.cpu_m, self.cpu_v))


def make_model(init_path=None, tiny=False, gc_policy="full", seed=0):
    if tiny:
        cfg = dict(vocab_size=512, d_model=64, n_layers=8, n_heads=4, n_kv_heads=2, ffn_hidden=128)
        torch.manual_seed(seed)
        model = TrinityLM(ModelConfig(**cfg)).to("cuda", dtype=torch.float32)
        return model
    ck = torch.load(init_path or INIT, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["cfg"]); cfg.fast_causal = False; cfg.max_seq_len = max(cfg.max_seq_len, 1024)
    model = TrinityLM(cfg).to("cuda", dtype=torch.float32)
    model.load_state_dict(ck["model"])
    split_ffn_inplace(model, int((ck.get("expansion") or {}).get("old_ffn", 2816)))
    if gc_policy == "full":
        model.grad_checkpointing = True
    else:
        model.grad_checkpointing = False
    return model


def make_optim(model, lr):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 and "embed" not in n else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)


def run_mode(mode, make_model_fn, plan, batch_fn, banks, req_fields, steps=230, warmup=30,
             lr=3e-4, lr_total_steps=1220, accum=4, store=None, capture_states=False, gc_policy="full"):
    dev = torch.device("cuda")
    model = make_model_fn()
    optim = make_optim(model, lr)
    all_named = [(n, p) for n, p in model.named_parameters()]
    n2p = dict(all_named)
    fixed_banks = []
    for b in banks:
        en = []; off = 0
        for n, _, _, num in b["entries"]:
            p = n2p[n]; en.append((n, p, off, p.numel())); off += p.numel()
        fixed_banks.append({"bank": b["bank"], "entries": en, "numel": off})
    banks = fixed_banks
    bank_names = [set(n for n, _, _, _ in b["entries"]) for b in banks]
    max_numel = max(b["numel"] for b in banks)
    # GPU slots
    nslots = 0 if mode == "M0" or mode == "M1" else (1 if mode == "M2" else 2)
    if mode == "M1": nslots = 1
    slot_m = [torch.empty(max_numel, dtype=torch.float32, device=dev) for _ in range(nslots)]
    slot_v = [torch.empty(max_numel, dtype=torch.float32, device=dev) for _ in range(nslots)]
    step_tensors = {}
    if mode != "M0":
        for n, p in all_named:
            step_tensors[n] = torch.zeros((), dtype=torch.float32, device=dev)
    copy_stream = torch.cuda.Stream() if mode in ("M2", "M3") else None
    bytes_h2d = bytes_d2h = 0
    exposed_list = []
    exposed_errors = []
    per_step = []
    # M2 state
    slot_bank = None; slot_dirty = False; update_event = None; ready_event = None; ready_pending = False
    # M3 slots state
    slots = [{"bank": None, "dirty": False, "update": None, "ready": None, "ready_pending": False} for _ in range(max(0, nslots))]

    def inject(bi, sm, sv):
        stp = float(store.bank_step[bi])
        for n, p, off, num in banks[bi]["entries"]:
            step_tensors[n].fill_(stp)
            optim.state[p] = {"step": step_tensors[n],
                              "exp_avg": sm[off:off + num].view(p.shape),
                              "exp_avg_sq": sv[off:off + num].view(p.shape)}

    def clear_state(bi):
        for n, p, off, num in banks[bi]["entries"]:
            optim.state.pop(p, None)

    def load_h2d(bi, sm, sv):
        nonlocal bytes_h2d
        n = banks[bi]["numel"]
        sm[:n].copy_(store.cpu_m[bi], non_blocking=True)
        sv[:n].copy_(store.cpu_v[bi], non_blocking=True)
        bytes_h2d += n * 8

    def store_d2h(bi, sm, sv):
        nonlocal bytes_d2h
        n = banks[bi]["numel"]
        store.cpu_m[bi].copy_(sm[:n], non_blocking=True)
        store.cpu_v[bi].copy_(sv[:n], non_blocking=True)
        bytes_d2h += n * 8

    torch.cuda.reset_peak_memory_stats()
    write_engine_status(mode, 0, steps, None, 0.0, state="training")
    t_loop = 0.0
    for step in range(steps):
        bi = int(plan[step])
        lr_s = lr_at(step, lr, 50, lr_total_steps, 0.1)
        for g in optim.param_groups: g["lr"] = lr_s
        need_wait = False
        bwd_done = opt_start = None
        # schedule copies at step start (M2/M3)
        if mode == "M2":
            if bi != slot_bank:
                with torch.cuda.stream(copy_stream):
                    if slot_bank is not None and slot_dirty:
                        copy_stream.wait_event(update_event)
                        store_d2h(slot_bank, slot_m[0], slot_v[0])
                    load_h2d(bi, slot_m[0], slot_v[0])
                    ready_event = torch.cuda.Event(); ready_event.record()
                slot_bank = bi; slot_dirty = False; need_wait = True
            elif slot_dirty:
                need_wait = False  # same slot/current compute stream owns it
        elif mode == "M3":
            cur_idx = next((i for i, s in enumerate(slots) if s["bank"] == bi), None)
            if cur_idx is None:
                # choose victim slot (prefer bank None else not current)
                cur_idx = next((i for i, s in enumerate(slots) if s["bank"] is None), 0)
                v = slots[cur_idx]
                with torch.cuda.stream(copy_stream):
                    if v["bank"] is not None and v["dirty"]:
                        copy_stream.wait_event(v["update"]); store_d2h(v["bank"], slot_m[cur_idx], slot_v[cur_idx]); v["dirty"] = False
                    load_h2d(bi, slot_m[cur_idx], slot_v[cur_idx])
                    v["ready"] = torch.cuda.Event(); v["ready"].record()
                v["bank"] = bi; v["dirty"] = False; v["ready_pending"] = True; need_wait = True
            elif slots[cur_idx]["ready_pending"]:
                need_wait = True
            # prefetch next distinct bank into other slot
            if step + 1 < steps:
                nb = int(plan[step + 1])
                if nb != bi and not any(s["bank"] == nb for s in slots):
                    oi = 1 - cur_idx if len(slots) == 2 else 0
                    o = slots[oi]
                    with torch.cuda.stream(copy_stream):
                        if o["bank"] is not None and o["dirty"]:
                            copy_stream.wait_event(o["update"]); store_d2h(o["bank"], slot_m[oi], slot_v[oi]); o["dirty"] = False
                        load_h2d(nb, slot_m[oi], slot_v[oi])
                        o["ready"] = torch.cuda.Event(); o["ready"].record()
                    o["bank"] = nb; o["dirty"] = False; o["ready_pending"] = True
        # compute step
        torch.cuda.synchronize() if mode in ("M0", "M1") else None
        t0 = time.perf_counter()
        for n, p in all_named:
            p.requires_grad_(n in bank_names[bi])
        optim.zero_grad(set_to_none=True)
        loss_t = torch.zeros((), device=dev, dtype=torch.float32)
        for mi in range(accum):
            x, y = batch_fn(step, mi)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, targets=y)
            (loss / accum).backward()
            loss_t = loss_t + loss.detach().float() / accum
        active_grads = [p for _, p in all_named if p.requires_grad and p.grad is not None]
        torch.nn.utils.clip_grad_norm_(active_grads, 1.0)
        if mode in ("M2", "M3"):
            bwd_done = torch.cuda.Event(enable_timing=True); bwd_done.record()
            if need_wait:
                if mode == "M2":
                    torch.cuda.current_stream().wait_event(ready_event)
                else:
                    torch.cuda.current_stream().wait_event(slots[cur_idx]["ready"])
                    slots[cur_idx]["ready_pending"] = False
                opt_start = torch.cuda.Event(enable_timing=True); opt_start.record()
            else:
                opt_start = torch.cuda.Event(enable_timing=True); opt_start.record()
        # optimizer
        if mode == "M0":
            optim.step()
        elif mode == "M1":
            # synchronous load -> step -> synchronous writeback
            nb = banks[bi]["numel"]
            slot_m[0][:nb].copy_(store.cpu_m[bi], non_blocking=False); slot_v[0][:nb].copy_(store.cpu_v[bi], non_blocking=False)
            bytes_h2d += nb * 8
            inject(bi, slot_m[0], slot_v[0])
            optim.step(); clear_state(bi)
            store.cpu_m[bi].copy_(slot_m[0][:nb], non_blocking=False); store.cpu_v[bi].copy_(slot_v[0][:nb], non_blocking=False)
            bytes_d2h += nb * 8
            store.bank_step[bi] += 1
        elif mode == "M2":
            inject(bi, slot_m[0], slot_v[0])
            optim.step(); clear_state(bi)
            store.bank_step[bi] += 1
            slot_dirty = True
            update_event = torch.cuda.Event(); update_event.record()
        elif mode == "M3":
            inject(bi, slot_m[cur_idx], slot_v[cur_idx])
            optim.step(); clear_state(bi)
            store.bank_step[bi] += 1
            slots[cur_idx]["dirty"] = True
            slots[cur_idx]["update"] = torch.cuda.Event(); slots[cur_idx]["update"].record()
        if mode in ("M0", "M1"):
            torch.cuda.synchronize()
        else:
            torch.cuda.current_stream().synchronize()
        dt = time.perf_counter() - t0
        t_loop += dt
        if mode in ("M2", "M3") and opt_start is not None and bwd_done is not None:
            try:
                exposed_list.append(bwd_done.elapsed_time(opt_start) / 1000.0)
            except Exception as e:
                exposed_errors.append(str(e))
        if step >= warmup:
            per_step.append(dt)
        write_engine_status(mode, step + 1, steps, float(loss_t), dt, state="training")
        if step < 8 or step % 50 == 0 or step == steps - 1:
            print(f"[{mode}] step {step+1}/{steps} bank={bi} loss={float(loss_t):.4f} dt={dt*1000:.1f}ms alloc={torch.cuda.memory_allocated()/1024**2:.0f}MB", flush=True)
    # flush dirty states
    t_flush0 = time.perf_counter()
    if mode == "M2" and slot_bank is not None and slot_dirty:
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(update_event); store_d2h(slot_bank, slot_m[0], slot_v[0])
        torch.cuda.synchronize()
    elif mode == "M3":
        for i, s in enumerate(slots):
            if s["bank"] is not None and s["dirty"]:
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(s["update"]); store_d2h(s["bank"], slot_m[i], slot_v[i])
        torch.cuda.synchronize()
    t_flush = time.perf_counter() - t_flush0
    # capture final weights/states for compare (optional)
    cap = None
    if capture_states:
        cap = {"weights": {n: p.detach().cpu().clone() for n, p in all_named}}
        if mode == "M0":
            # states on GPU -> CPU flat in same layout
            st = []
            for b in banks:
                m = torch.zeros(b["numel"], dtype=torch.float32); v = torch.zeros(b["numel"], dtype=torch.float32)
                for n, p, off, num in b["entries"]:
                    s = optim.state.get(p)
                    if s:
                        m[off:off + num] = s["exp_avg"].detach().float().cpu().reshape(-1)
                        v[off:off + num] = s["exp_avg_sq"].detach().float().cpu().reshape(-1)
                st.append((m, v))
            cap["states"] = st
            cap["bank_steps"] = [int(optim.state[banks[bi]["entries"][0][1]]["step"].item()) if optim.state.get(banks[bi]["entries"][0][1]) else 0 for bi in range(len(banks))]
        else:
            cap["states"] = [(m.cpu().clone(), v.cpu().clone()) for m, v in zip(store.cpu_m, store.cpu_v)]
            cap["bank_steps"] = list(store.bank_step)
    write_engine_status(mode, steps, steps, float(loss_t) if "loss_t" in locals() else None,
                        float(np.median(per_step)) if per_step else 0.0, state="done")
    res = {"mode": mode, "gc_policy": gc_policy, "steps": steps, "warmup": warmup,
           "loop_time_s": round(t_loop, 2), "flush_s": round(t_flush, 3), "total_time_s": round(t_loop + t_flush, 2),
           "timed_steps": len(per_step), "tok_s_timed": round(len(per_step) * 4096 / max(1e-9, sum(per_step)), 1),
           "step_ms_median": round(float(np.median(per_step)) * 1000, 2) if per_step else None,
           "step_ms_p95": round(float(np.percentile(per_step, 95)) * 1000, 2) if per_step else None,
           "exposed_wait_ms_median": (round(float(np.median(exposed_list)) * 1000, 2) if exposed_list else None),
           "exposed_wait_samples": len(exposed_list), "exposed_wait_errors": exposed_errors[:3], "events_enable_timing": True,
           "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
           "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1),
           "h2d_bytes": bytes_h2d, "d2h_bytes": bytes_d2h, "h2d_GB": round(bytes_h2d / 1e9, 3), "d2h_GB": round(bytes_d2h / 1e9, 3),
           "slot_hits": None}
    del model, optim, slot_m, slot_v
    torch.cuda.empty_cache(); gc.collect()
    return res, cap


def compare_caps(base, cap, tag):
    wmax = 0.0; wmean = 0.0; n = 0
    for k in base["weights"]:
        d = (base["weights"][k].float() - cap["weights"][k].float()).abs()
        wmax = max(wmax, float(d.max().item())); wmean += float(d.mean().item()); n += 1
    smax = 0.0; smean = 0.0; sn = 0
    for (m0, v0), (m1, v1) in zip(base["states"], cap["states"]):
        dm = (m0 - m1).abs(); dv = (v0 - v1).abs()
        smax = max(smax, float(dm.max().item()), float(dv.max().item())); smean += float(dm.mean().item()) + float(dv.mean().item()); sn += 2
    return {"weights_max_abs": wmax, "weights_mean_abs": wmean / max(1, n), "states_max_abs": smax, "states_mean_abs": smean / max(1, sn),
            "base_bank_steps": base.get("bank_steps"), "bank_steps": cap.get("bank_steps")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="M0,M1,M2,M3,M4")
    ap.add_argument("--steps", type=int, default=230)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=str(OUT / "engine_v0_results.json"))
    ap.add_argument("--budget-min", type=float, default=45.0)
    args = ap.parse_args()
    t_start = time.time()
    if args.tiny:
        print("TINY TEST", flush=True)
        plan = np.array([0, 1, 2, 3] * 4, dtype=np.int64)
        data = {s: [torch.randint(0, 512, (1, 32), device="cuda") for _ in range(4)] for s in range(len(plan))}
        def batch_fn(step, mi):
            z = data[step][mi]; return z[:, :-1], z[:, 1:]
        mk = lambda: make_model(tiny=True, seed=0)
        model0 = mk(); banks = bank_map(model0, 4); del model0
        store = FlatStateStore(banks, pin=True) if torch.cuda.is_available() else None
        caps = {}
        for mode in ["M0", "M1", "M2", "M3"]:
            store.reset()
            res, cap = run_mode(mode, mk, plan, batch_fn, banks, None, steps=len(plan), warmup=0,
                                lr=1e-3, lr_total_steps=len(plan), accum=2, store=store, capture_states=True)
            caps[mode] = cap; print("TINY", mode, res["timed_steps"], res["loop_time_s"], flush=True)
            if mode != "M0":
                print("CMP", mode, compare_caps(caps["M0"], cap, mode), flush=True)
        return
    # real 438M
    plan_all = json.loads((B4_DIR / "plans.json").read_text(encoding="utf-8"))["rot"]
    si = json.loads((B4_DIR / "sample_index.json").read_text(encoding="utf-8"))["sample_index"]
    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    shard = torch.from_file(str(DATA_DIR / "tr_00000.bin"), shared=False, size=int(meta["total_tokens"]), dtype=torch.int16)
    plan = np.array(plan_all[:args.steps], dtype=np.int64)
    def batch_fn(step, mi):
        off = int(si[step][mi][1]); seg = shard[off:off + 1025].to(torch.long)
        return seg[:-1].unsqueeze(0).cuda(), seg[1:].unsqueeze(0).cuda()
    # banks from a model (no CUDA init of model? it will init but we need mapping; load once)
    m_tmp = make_model()
    banks = bank_map(m_tmp, 4); del m_tmp; torch.cuda.empty_cache()
    store = FlatStateStore(banks, pin=True)
    results = {}; caps = {}
    budget_s = args.budget_min * 60
    best_m2m3 = None
    for mode in [m.strip() for m in args.modes.split(",")]:
        if time.time() - t_start > budget_s:
            print("BUDGET_EXCEEDED before", mode, flush=True); break
        try:
            store.reset()
            if mode == "M4":
                base_mode = best_m2m3 or "M2"
                # choose best M2/M3 by timed tok/s
                if "M2" in results and "M3" in results:
                    base_mode = "M2" if results["M2"]["tok_s_timed"] >= results["M3"]["tok_s_timed"] else "M3"
                print(f"[M4] using base {base_mode}, gc_policy=none", flush=True)
                res, cap = run_mode(base_mode, lambda: make_model(gc_policy="none"), plan, batch_fn, banks, None,
                                    steps=args.steps, warmup=args.warmup, store=store, capture_states=True, gc_policy="none")
                res["mode"] = "M4"; res["base_mode"] = base_mode
            else:
                res, cap = run_mode(mode, lambda: make_model(gc_policy="full"), plan, batch_fn, banks, None,
                                    steps=args.steps, warmup=args.warmup, store=store, capture_states=True, gc_policy="full")
            results[mode] = res; caps[mode] = cap
            if mode in ("M2", "M3") and best_m2m3 is None:
                best_m2m3 = mode
            print(json.dumps(res, ensure_ascii=False), flush=True)
        except Exception as e:
            print("MODE_FAILED", mode, repr(e), flush=True)
            traceback.print_exc()
            results[mode] = {"mode": mode, "error": str(e)[:400]}
    # compare to M0
    cmp = {}
    if "M0" in caps:
        for mode, cap in caps.items():
            if mode == "M0": continue
            try: cmp[mode] = compare_caps(caps["M0"], cap, mode)
            except Exception as e: cmp[mode] = {"error": str(e)[:200]}
    out = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": args.steps, "warmup": args.warmup,
           "pinned_state_GB": round(store.bytes_total() / 1e9, 4) if store else 0,
           "results": results, "compare_to_M0": cmp, "elapsed_s": round(time.time() - t_start, 1)}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
