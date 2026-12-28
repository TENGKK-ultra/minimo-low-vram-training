# -*- coding: utf-8 -*-
"""M2 正确性验证（287M, 小步数 8 步 / seq 256）：
1) 对比 rotate_opt（AdamW 状态常驻 GPU）与 rotate_opt_m2（pinned CPU + 单槽异步）最终权重；
2) 每 bank AdamW step 数、m/v 状态一致性；
3) 冻结参数逐步不变、活跃参数发生更新；
4) 完整断点恢复：M2 跑 4 步保存（模型/状态/步数/计划位置）→ 新进程状态恢复跑后 4 步，与连续 8 步结果一致。
只读基础权重与 corpus_v3 数据；不覆盖任何历史文件。
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HOME = Path(r"."); sys.path.insert(0, str(HOME))
from bench_pretrain_287m import bank_map
from model_v2 import ModelConfig, TrinityLM

BASE = HOME / "checkpoints/p4_v1_287m_28m/V1_287M_28M_fp32_resume_step6899.pt"
DATA = Path(r"data/corpus_v3/clean")
OUT = HOME / "perf_results" / "verify_rotate_m2.json"


def build_banks(model):
    banks = bank_map(model, 4); rich = []
    for b in banks:
        off = 0; ents = []
        for n, p in b: ents.append((n, p, off, p.numel())); off += p.numel()
        rich.append({"entries": ents, "numel": off})
    return rich


def make_batches(data, seq, accum, nsteps, seed=999):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nsteps):
        stepb = []
        for _ in range(accum):
            pos = int(rng.integers(0, len(data) - seq - 1)); t = data[pos:pos + seq + 1]
            stepb.append((torch.from_numpy(t[:-1].astype(np.int64)).unsqueeze(0), torch.from_numpy(t[1:].astype(np.int64)).unsqueeze(0)))
        out.append(stepb)
    return out


def init_model(cfg, dev):
    ck = torch.load(BASE, map_location="cpu", weights_only=False)
    model = TrinityLM(cfg).to(dev, dtype=torch.float32); model.load_state_dict(ck["model_fp32"], strict=True); del ck
    return model


def run_a(model, opt, banks, batches, plan, dev, lr, audit_frozen=False):
    named = [(n, p) for n, p in model.named_parameters()]; names_by_bank = [set(n for n, _, _, _ in b["entries"]) for b in banks]
    frozen_ok = True; changed = [False] * 4
    for si, (bi, stepb) in enumerate(zip(plan, batches)):
        for g in opt.param_groups: g["lr"] = lr
        active = names_by_bank[bi]
        before = {n: p.detach().clone() for n, p in named if n not in active} if audit_frozen else None
        opt.zero_grad(set_to_none=True)
        for n, p in named: p.requires_grad_(n in active)
        for x, y in stepb:
            x = x.to(dev); y = y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, targets=y, loss_only=True, loss_normalizer=float(x.numel()))
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for n, p in named if p.requires_grad and p.grad is not None], 1.0)
        opt.step(); torch.cuda.current_stream().synchronize()
        if audit_frozen:
            for n, p in named:
                if n in before and not torch.equal(p.detach(), before[n]): frozen_ok = False
        for n, p, off, num in banks[bi]["entries"]: changed[bi] = True
    return {"frozen_ok": frozen_ok, "changed": changed}


def run_m2(model, opt, banks, batches, plan, dev, lr, store=None, start_i=0, bstep=None, audit_frozen=False):
    named = [(n, p) for n, p in model.named_parameters()]; names_by_bank = [set(n for n, _, _, _ in b["entries"]) for b in banks]
    max_numel = max(b["numel"] for b in banks)
    if store is None:
        store = {"m": [torch.zeros(b["numel"], dtype=torch.float32).pin_memory() for b in banks],
                 "v": [torch.zeros(b["numel"], dtype=torch.float32).pin_memory() for b in banks],
                 "bstep": [0, 0, 0, 0]}
    bstep = bstep or store["bstep"]
    slot_m = torch.empty(max_numel, dtype=torch.float32, device=dev); slot_v = torch.empty(max_numel, dtype=torch.float32, device=dev)
    step_t = {n: torch.zeros((), dtype=torch.float32, device=dev) for n, _ in named}
    copy_stream = torch.cuda.Stream(); slot_bank = None; slot_dirty = False; update_event = None; ready_event = None
    frozen_ok = True
    for si in range(start_i, len(batches)):
        bi = plan[si]; stepb = batches[si]
        for g in opt.param_groups: g["lr"] = lr
        active = names_by_bank[bi]
        before = {n: p.detach().clone() for n, p in named if n not in active} if audit_frozen else None
        need_wait = False
        if bi != slot_bank:
            with torch.cuda.stream(copy_stream):
                if slot_bank is not None and slot_dirty:
                    copy_stream.wait_event(update_event)
                    nn = banks[slot_bank]["numel"]; store["m"][slot_bank].copy_(slot_m[:nn], non_blocking=True); store["v"][slot_bank].copy_(slot_v[:nn], non_blocking=True)
                nn = banks[bi]["numel"]; slot_m[:nn].copy_(store["m"][bi], non_blocking=True); slot_v[:nn].copy_(store["v"][bi], non_blocking=True)
                ready_event = torch.cuda.Event(); ready_event.record()
            slot_bank = bi; slot_dirty = False; need_wait = True
        opt.zero_grad(set_to_none=True)
        for n, p in named: p.requires_grad_(n in active)
        for x, y in stepb:
            x = x.to(dev); y = y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, targets=y, loss_only=True, loss_normalizer=float(x.numel()))
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for n, p in named if p.requires_grad and p.grad is not None], 1.0)
        if need_wait: torch.cuda.current_stream().wait_event(ready_event)
        for n, p, off, num in banks[bi]["entries"]:
            step_t[n].fill_(float(bstep[bi])); opt.state[p] = {"step": step_t[n], "exp_avg": slot_m[off:off + num].view(p.shape), "exp_avg_sq": slot_v[off:off + num].view(p.shape)}
        opt.step()
        for n, p, off, num in banks[bi]["entries"]: opt.state.pop(p, None)
        bstep[bi] += 1; slot_dirty = True; update_event = torch.cuda.Event(); update_event.record()
        torch.cuda.current_stream().synchronize()
        if audit_frozen:
            for n, p in named:
                if n in before and not torch.equal(p.detach(), before[n]): frozen_ok = False
    if slot_bank is not None and slot_dirty:
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(update_event)
            nn = banks[slot_bank]["numel"]; store["m"][slot_bank].copy_(slot_m[:nn], non_blocking=True); store["v"][slot_bank].copy_(slot_v[:nn], non_blocking=True)
        torch.cuda.synchronize()
    store["bstep"] = bstep
    return store, frozen_ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seq", type=int, default=256); ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args(); dev = torch.device("cuda")
    arrs = [np.fromfile(p, dtype=np.uint16) for p in sorted(DATA.glob("tokens_*.bin"))]; data = np.concatenate(arrs); del arrs
    ck = torch.load(BASE, map_location="cpu", weights_only=False); cfgd = ck["cfg"]; del ck
    cfg = ModelConfig(**cfgd); cfg.max_seq_len = max(cfg.max_seq_len, args.seq)
    batches = make_batches(data, args.seq, args.accum, args.steps)
    plan = [i % 4 for i in range(args.steps)]
    res = {"plan": plan, "steps": args.steps, "seq": args.seq, "accum": args.accum}
    # --- A: GPU states ---
    model_a = init_model(cfg, dev); banks_a = build_banks(model_a); init_w = {n: p.detach().cpu().clone() for n, p in model_a.named_parameters()}
    decay = [p for n, p in model_a.named_parameters() if p.ndim >= 2 and "embed" not in n]; nod = [p for n, p in model_a.named_parameters() if not (p.ndim >= 2 and "embed" not in n)]
    opt_a = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    ra = run_a(model_a, opt_a, banks_a, batches, plan, dev, args.lr, audit_frozen=True)
    sd_a = model_a.state_dict(); w_a = {n: sd_a[n].detach().cpu().clone() for n, _ in model_a.named_parameters()}
    a_states = []
    for b in banks_a:
        m = torch.zeros(b["numel"], dtype=torch.float32); v = torch.zeros(b["numel"], dtype=torch.float32)
        for n, p, off, num in b["entries"]:
            stt = opt_a.state.get(p)
            if stt:
                m[off:off + num] = stt["exp_avg"].detach().float().cpu().reshape(-1); v[off:off + num] = stt["exp_avg_sq"].detach().float().cpu().reshape(-1)
        a_states.append((m, v))
    a_bstep = []
    for b in banks_a:
        p0 = b["entries"][0][1]; stt = opt_a.state.get(p0)
        a_bstep.append(int(stt["step"].item()) if stt is not None else 0)
    del model_a, opt_a; torch.cuda.empty_cache()
    # --- B: M2 ---
    model_b = init_model(cfg, dev); banks_b = build_banks(model_b)
    decayb = [p for n, p in model_b.named_parameters() if p.ndim >= 2 and "embed" not in n]; nodb = [p for n, p in model_b.named_parameters() if not (p.ndim >= 2 and "embed" not in n)]
    opt_b = torch.optim.AdamW([{"params": decayb, "weight_decay": 0.1}, {"params": nodb, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    store_b, frozen_b = run_m2(model_b, opt_b, banks_b, batches, plan, dev, args.lr, audit_frozen=True)
    sd_b = model_b.state_dict(); w_b = {n: sd_b[n].detach().cpu().clone() for n, _ in model_b.named_parameters()}
    dmax = max(float((w_a[n] - w_b[n]).abs().max()) for n in w_a)
    change_max = max(float((w_b[n] - init_w[n]).abs().max()) for n in w_b)
    state_diffs = []
    for bi, b in enumerate(banks_b):
        m0, v0 = a_states[bi]; m1 = store_b["m"][bi]; v1 = store_b["v"][bi]
        state_diffs.append({"bank": bi, "m_max_abs": float((m0 - m1).abs().max()), "v_max_abs": float((v0 - v1).abs().max())})
    res["A_vs_B"] = {"weight_max_abs": dmax, "weight_change_max": change_max, "state_diffs": state_diffs, "m2_bstep": store_b["bstep"],
                     "a_bstep_first": a_bstep, "frozen_ok_A": ra["frozen_ok"], "frozen_ok_B": frozen_b}
    del model_b, opt_b; torch.cuda.empty_cache()
    # --- Resume test: M2 4 steps -> save -> reload -> 4 more; compare with continuous 8 ---
    model_c = init_model(cfg, dev); banks_c = build_banks(model_c)
    opt_c = torch.optim.AdamW([{"params": [p for n, p in model_c.named_parameters() if p.ndim >= 2 and "embed" not in n], "weight_decay": 0.1},
                               {"params": [p for n, p in model_c.named_parameters() if not (p.ndim >= 2 and "embed" not in n)], "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    store_c, _ = run_m2(model_c, opt_c, banks_c, batches[:4], plan[:4], dev, args.lr)
    ck_state = {"model": {n: p.detach().cpu().clone() for n, p in model_c.state_dict().items()}, "store_m": [m.clone() for m in store_c["m"]], "store_v": [v.clone() for v in store_c["v"]], "bstep": list(store_c["bstep"]), "plan_pos": 4}
    del model_c, opt_c, store_c; torch.cuda.empty_cache()
    model_d = init_model(cfg, dev); model_d.load_state_dict(ck_state["model"], strict=True); banks_d = build_banks(model_d)
    opt_d = torch.optim.AdamW([{"params": [p for n, p in model_d.named_parameters() if p.ndim >= 2 and "embed" not in n], "weight_decay": 0.1},
                               {"params": [p for n, p in model_d.named_parameters() if not (p.ndim >= 2 and "embed" not in n)], "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    store_d = {"m": [m.pin_memory() for m in ck_state["store_m"]], "v": [v.pin_memory() for v in ck_state["store_v"]], "bstep": list(ck_state["bstep"])}
    store_d, _ = run_m2(model_d, opt_d, banks_d, batches, plan, dev, args.lr, store=store_d, start_i=4)
    sd_d = model_d.state_dict(); w_d = {n: sd_d[n].detach().cpu().clone() for n, _ in model_d.named_parameters()}
    rmax = max(float((w_b[n] - w_d[n]).abs().max()) for n in w_b)
    res["resume"] = {"weight_max_abs_vs_continuous": rmax, "bstep_after_resume": store_d["bstep"], "ok": rmax < 1e-6}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("VERIFY", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
