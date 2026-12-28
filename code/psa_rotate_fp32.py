"""438M 分区 FP32 主权重轮换训练（GPT 复审重点）：
- FP32 主权重 + BF16 autocast 计算；只对当前激活区块求梯度（冻结区块 requires_grad=False，梯度为 None，不更新）
- 支持 --banks 4/8/16 区块粒度与 --rotate-every N（每步轮换 / 每 N 步轮换）
- 支持 --offload-optimizer：非激活区块 AdamW 状态驻留 CPU 内存（64GB），每步只把当前区块状态换入 GPU；
  默认先尝试全部 AdamW 状态常驻 GPU（激活区块少，梯度只占 1/k，8GB 可能放得下）
- 计时在每步前后 torch.cuda.synchronize()，训练时间含同步（GPT 复审要求）
- v4_clean 四域数据，seed 11，1220 步 × 4×1024 = 5M token，LR 3e-4 warmup50 cosine→0.1
输出 data/runs/psa_rotfp32_20261225/<tag>/ + perf_results/psa_rotate_fp32_<tag>.json
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from model_v2 import ModelConfig, TrinityLM
from model_v3 import split_ffn_inplace, merge_ffn_inplace
from psa_stage1 import DATA_DIR, build_data, FixedVal, lr_at, make_optimizer


def safe_write(path: Path, txt: str):
    tmp = path.with_suffix(".tmp")
    try: tmp.write_text(txt, encoding="utf-8")
    except Exception: pass
    for _ in range(12):
        try: os.replace(tmp, path); return
        except PermissionError: time.sleep(0.05)
        except Exception: break
    try: path.write_text(txt, encoding="utf-8")
    except Exception: pass


def bank_map(model, n_banks):
    nl = len(model.blocks)
    bounds = [round(i * nl / n_banks) for i in range(n_banks + 1)]
    layer_bank = {}
    for bi in range(n_banks):
        for l in range(bounds[bi], bounds[bi + 1]):
            layer_bank[l] = bi
    banks = [[] for _ in range(n_banks)]
    for n, p in model.named_parameters():
        if n == "embed.weight":
            bi = 0
        elif n == "norm.weight":
            bi = n_banks - 1
        elif n.startswith("blocks."):
            l = int(n.split(".")[1]); bi = layer_bank[l]
        else:
            bi = 0
        banks[bi].append((n, p))
    all_ids = {id(p) for _, p in model.named_parameters()}
    assert {id(p) for b in banks for _, p in b} == all_ids
    info = [{"bank": i, "params": int(sum(p.numel() for _, p in b)), "layers": [l for l, bi in layer_bank.items() if bi == i]} for i, b in enumerate(banks)]
    return banks, bounds, info


def build_plan(n_banks, rotate_every, steps, seed):
    rng = np.random.default_rng(seed)
    plan = []
    cycles = (steps + n_banks * rotate_every - 1) // (n_banks * rotate_every)
    for c in range(cycles):
        perm = rng.permutation(n_banks)
        for b in perm:
            plan.extend([int(b)] * rotate_every)
    return np.array(plan[:steps], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="RotFP32_b4")
    ap.add_argument("--init", default="checkpoints/minimo_v3_438m_newinit_init/model_init.pt")
    ap.add_argument("--mode", default="rotate", choices=["rotate", "full"], help="full=全参 FP32 对照（300M 归因控制）")
    ap.add_argument("--banks", type=int, default=4)
    ap.add_argument("--rotate-every", type=int, default=1)
    ap.add_argument("--offload-optimizer", action="store_true")
    ap.add_argument("--steps", type=int, default=1220)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--eval-per-set-small", type=int, default=4)
    ap.add_argument("--eval-per-set-full", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--out-root", default=r"L:\MINIMO_PSA\runs\psa_rotfp32_20261225")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-save-fp32-master", action="store_true", help="默认同时保存 FP32 主权重训练检查点与 BF16 部署权重")
    ap.add_argument("--no-split", action="store_true", help="300M 等未扩容模型：不做 SplitSwiGLU 拆分")
    args = ap.parse_args()
    if args.smoke:
        args.steps = min(args.steps, 36)
    t_start = time.time()
    tag = args.tag
    run_dir = Path(args.out_root) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    samples_per_step = 4  # build_data() 固定每步 4 个样本（[steps][4]）
    if args.batch * args.accum != samples_per_step:
        raise SystemExit(f"--batch x --accum must equal {samples_per_step} (sample_index has 4 samples/step); got {args.batch} x {args.accum}")
    toks_per_step = samples_per_step * args.seq
    sample_index, dom_seq, rot_seq, dom_bank, _, _ = build_data(meta, manifest, args.steps, args.seed, args.seq, run_dir)
    fval = FixedVal(DATA_DIR, meta, args.seq, max(args.eval_per_set_small, args.eval_per_set_full))
    batches_small = fval.batches(args.eval_per_set_small)
    batches_full = fval.batches(args.eval_per_set_full)
    shard_t = torch.from_file(str(DATA_DIR / "tr_00000.bin"), shared=False, size=int(meta["total_tokens"]), dtype=torch.int16)
    plan = build_plan(args.banks, args.rotate_every, args.steps, args.seed) if args.mode == "rotate" else np.zeros(args.steps, dtype=np.int64)

    ck = torch.load(ROOT / args.init if not Path(args.init).is_absolute() else args.init, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["cfg"]); cfg.fast_causal = False
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq)
    model = TrinityLM(cfg).to(dev, dtype=torch.float32)
    model.load_state_dict(ck["model"])
    if not args.no_split:
        split_ffn_inplace(model, int((ck.get("expansion") or {}).get("old_ffn", 2816)))
    if not args.no_grad_checkpoint:
        model.grad_checkpointing = True
    model.train()
    banks, bounds, binfo = bank_map(model, args.banks)
    all_named = [(n, p) for n, p in model.named_parameters()]
    total_params = sum(p.numel() for _, p in all_named)
    optim = make_optimizer(model, args.lr)  # foreach=False
    print(f"[{tag}] FP32 master + BF16 autocast, mode={args.mode}, banks={args.banks} rotate_every={args.rotate_every} "
          f"offload={args.offload_optimizer} gc={not args.no_grad_checkpoint} params={total_params:,} bounds={bounds}", flush=True)
    print(f"[{tag}] bank params: " + ", ".join(f"b{b['bank']}={b['params']/1e6:.1f}M(l{b['layers'][0]}-{b['layers'][-1]})" for b in binfo), flush=True)

    status_dir = ROOT / "checkpoints" / f"psa_rotfp32_{tag}"; status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / "status.json"; status_pub = ROOT / "perf_results" / "psa_rotate_fp32_status.json"
    st = {"schema_version": 1, "pid": os.getpid(), "state": "training", "project": f"MINIMO FP32 轮换 · {tag} · 438M/{args.banks}块/每{args.rotate_every}步",
          "step": 0, "total_steps": args.steps, "loss": None, "tok_s": 0.0, "lr": 0.0, "val_loss": None,
          "tokens_seen": 0, "tokens_target": args.steps * toks_per_step, "size": "V3_B",
          "params": total_params, "tag": tag, "banks": args.banks, "rotate_every": args.rotate_every,
          "offload": args.offload_optimizer, "started_at": time.time(), "updated_at": time.time()}

    def write_status(**kw):
        st.update(kw); st["updated_at"] = time.time(); txt = json.dumps(st, ensure_ascii=False)
        safe_write(status_path, txt); safe_write(status_pub, txt)
    write_status()

    eval_steps = set(range(100, args.steps + 1, 100)) | {args.steps}
    report = {"tag": tag, "init": args.init, "mode": args.mode, "banks": args.banks, "rotate_every": args.rotate_every,
              "offload_optimizer": args.offload_optimizer, "grad_checkpoint": not args.no_grad_checkpoint,
              "steps": args.steps, "seed": args.seed, "precision": "fp32_master_bf16_autocast",
              "params": int(total_params), "bank_info": binfo, "plan": plan.tolist(), "evals": [], "losses": [], "audits": []}
    jsonl = (run_dir / f"{tag}_steps.jsonl").open("w", encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    train_time = 0.0
    state_cpu = {}
    audits_steps = {0, 1, 2, args.steps - 1}
    # 转移步审计：只抽查少量切换边界（最多 12 步），避免每步 CPU 克隆整网拖慢训练/污染计时
    trans = [s for s in range(1, args.steps) if int(plan[s]) != int(plan[s - 1])]
    if trans:
        picks = trans[:4] + trans[len(trans) // 2: len(trans) // 2 + 4] + trans[-4:]
        audits_steps |= set(picks[:12])
    if args.smoke:
        audits_steps = {0, 1, args.steps - 1}

    def restore_bank(bi):
        if not args.offload_optimizer:
            return
        for n, p in banks[bi]:
            rec = state_cpu.get(n)
            if rec is not None:
                sta = optim.state[p]
                sta["step"] = torch.tensor(rec["step"], dtype=torch.float32, device=dev)
                sta["exp_avg"] = rec["exp_avg"].to(dev, non_blocking=False)
                sta["exp_avg_sq"] = rec["exp_avg_sq"].to(dev, non_blocking=False)

    def offload_bank(bi):
        if not args.offload_optimizer:
            return
        for n, p in banks[bi]:
            sta = optim.state.get(p)
            if sta and "exp_avg" in sta:
                stp = sta.get("step", 0)
                stp = float(stp.item()) if torch.is_tensor(stp) else float(stp)
                state_cpu[n] = {"step": stp, "exp_avg": sta["exp_avg"].detach().to("cpu", copy=True),
                                "exp_avg_sq": sta["exp_avg_sq"].detach().to("cpu", copy=True)}
                optim.state[p] = {}

    wall_time = 0.0
    prev_bank = None
    for step in range(args.steps):
        wall_t0 = time.perf_counter()  # 端到端计时：包含 bank 切换时的 CPU<->GPU 搬运
        if args.mode == "full":
            bi = -1
        else:
            bi = int(plan[step])
            if bi != prev_bank:
                if prev_bank is not None:
                    offload_bank(prev_bank)
                restore_bank(bi)
                prev_bank = bi
        torch.cuda.synchronize(); step_t0 = time.perf_counter()
        lr = lr_at(step, args.lr, args.warmup, args.steps, args.min_lr_ratio)
        for g in optim.param_groups:
            g["lr"] = lr
        active_ids = {id(p) for _, p in all_named} if args.mode == "full" else {id(p) for _, p in banks[bi]}
        for _, p in all_named:
            p.requires_grad_(id(p) in active_ids)
        optim.zero_grad(set_to_none=True)
        audit_now = (step in audits_steps) and (step != 0 or True)
        frozen_cpu = None; active_cpu = None; frozen_names = None
        if audit_now:
            frozen_names = {n for n, p in all_named if not p.requires_grad}
            frozen_cpu = {n: p.detach().to("cpu", copy=True) for n, p in all_named if not p.requires_grad}
            active_cpu = {n: p.detach().to("cpu", copy=True) for n, p in all_named if p.requires_grad}
        loss_t = torch.zeros((), device=dev, dtype=torch.float32)
        for mi in range(args.accum):
            d_dom, off = sample_index[step][mi]
            seg = shard_t[off:off + args.seq + 1].to(torch.long)
            x = seg[:-1].unsqueeze(0).to(dev); y = seg[1:].unsqueeze(0).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, targets=y)
            (loss / args.accum).backward()
            loss_t = loss_t + loss.detach().float() / args.accum
        active_grads = [p for _, p in all_named if p.requires_grad and p.grad is not None]
        gn = torch.nn.utils.clip_grad_norm_(active_grads, 1.0)
        optim.step()
        if audit_now:
            frozen_ok = True; updated = 0; checked = 0; nonfinite = 0
            for n, p in all_named:
                if n in frozen_names:
                    if not torch.equal(p.detach().to("cpu"), frozen_cpu[n]):
                        frozen_ok = False
                elif n in active_cpu:
                    checked += 1
                    if not torch.isfinite(p.detach()).all(): nonfinite += 1
                    if (p.detach().to("cpu") - active_cpu[n]).abs().max().item() > 0: updated += 1
            report["audits"].append({"step": step + 1, "bank": bi, "frozen_bitwise_unchanged": bool(frozen_ok),
                                     "active_checked": checked, "active_updated": updated, "nonfinite_params": nonfinite})
            del frozen_cpu, active_cpu
        torch.cuda.synchronize()
        train_time += time.perf_counter() - step_t0
        wall_time += time.perf_counter() - wall_t0
        cur_loss = float(loss_t.item()); report["losses"].append(round(cur_loss, 5))
        step_done = step + 1
        dt = max(1e-6, time.time() - t_start)
        tok_s = step_done * toks_per_step / dt
        rec = {"tag": tag, "step": step_done, "bank": bi, "domain": int(dom_seq[step]), "loss": round(cur_loss, 6),
               "grad_norm": round(float(gn), 4), "lr": round(lr, 8), "train_time_s": round(train_time, 2)}
        jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n"); jsonl.flush()
        eta = int((args.steps - step_done) * train_time / max(1, step_done))
        write_status(step=step_done, loss=round(sum(report["losses"][-25:]) / min(25, len(report["losses"])), 4),
                     lr=round(lr, 6), tok_s=round(tok_s, 1), tokens_seen=step_done * toks_per_step, eta_sec=eta)
        if step_done in eval_steps:
            r = fval.eval(model, batches_small, dev, autocast_bf16=True)
            ev = {"step": step_done, "tokens_seen": step_done * args.batch * args.accum * args.seq,
                  "train_time_s": round(train_time, 1), "wall_time_s": round(wall_time, 1), "val_mean": r["mean"], "val_sets": r["sets"]}
            report["evals"].append(ev); write_status(val_loss=r["mean"])
            print(f"[{tag}] eval step {step_done}: mean={r['mean']} sets={r['sets']} (train {train_time:.0f}s)", flush=True)
        if step % args.log_every == 0 or step == args.steps - 1:
            tps = step_done * toks_per_step / max(1e-6, train_time)
            print(f"[{tag}] step {step_done}/{args.steps} bank={bi} loss={cur_loss:.4f} gn={float(gn):.3f} lr={lr:.2e} {tps:.0f} tok/s t={train_time:.0f}s alloc={torch.cuda.memory_allocated()/1024**2:.0f}MB", flush=True)
    jsonl.close()
    if args.mode == "rotate" and prev_bank is not None:
        offload_bank(prev_bank)
    torch.cuda.synchronize()
    report["train_time_s"] = round(train_time, 1)
    report["wall_s"] = round(time.time() - t_start, 1)
    report["tok_s_train_only"] = round(args.steps * toks_per_step / max(1e-6, train_time), 1)
    report["wall_time_s"] = round(wall_time, 1)
    report["tok_s_e2e"] = round(args.steps * toks_per_step / max(1e-6, wall_time), 1)
    report["optimizer_state_saved"] = False
    report["resume_note"] = "final_fp32.pt is FP32 master weights only; not a lossless resume checkpoint (no optimizer state/RNG/data cursor)"
    report["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
    report["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
    report["tokens_seen"] = args.steps * toks_per_step
    rf = fval.eval(model, batches_full, dev, autocast_bf16=True)
    report["final_full_eval"] = rf
    print(f"[{tag}] FINAL full eval: {rf} train_s={report['train_time_s']} tok_s_train_only={report['tok_s_train_only']} wall_s={report['wall_time_s']} tok_s_e2e={report['tok_s_e2e']} peak={report['peak_alloc_mb']}MB", flush=True)
    with (run_dir / f"{tag}_evals.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["step", "tokens_seen", "train_time_s", "val_mean"] + [f"val_{k}" for k in fval.keys])
        for ev in report["evals"]:
            w.writerow([ev["step"], ev["tokens_seen"], ev["train_time_s"], ev["val_mean"]] + [ev["val_sets"].get(k, "") for k in fval.keys])
        w.writerow([args.steps, report["tokens_seen"], report["train_time_s"], rf["mean"]] + [rf["sets"].get(k, "") for k in fval.keys])
    if not args.no_save:
        if not args.no_split:
            merge_ffn_inplace(model)
        # 1) FP32 主权重完整训练检查点（用于高精度续训/恢复；与 BF16 部署权重分开）
        if not args.no_save_fp32_master:
            fpf = run_dir / f"{tag}_final_fp32_master.pt"; tmpf = fpf.with_suffix(".tmp")
            torch.save({"model_fp32": {k: v.detach().to(torch.float32).cpu() for k, v in model.state_dict().items()},
                        "cfg": cfg.to_dict(), "step": args.steps, "val_sets": rf, "tokens_seen": report["tokens_seen"],
                        "size": "V3_B", "tag": tag, "dtype": "float32", "expansion": ck.get("expansion") or {},
                        "note": "FP32 master checkpoint (weights only); optimizer state/RNG/data cursor NOT included -> not a lossless resume checkpoint",
                        "init_from": args.init, "init_weight_dtype": "bf16" if "newinit" in args.init or "minimo_v3" in args.init or "minimo_v2" in args.init else "unknown"}, tmpf)
            os.replace(tmpf, fpf); report["final_fp32_master"] = str(fpf)
        # 2) BF16 部署权重
        fp = run_dir / f"{tag}_final_bf16.pt"; tmp = fp.with_suffix(".tmp")
        torch.save({"model": {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()},
                    "cfg": cfg.to_dict(), "step": args.steps, "val_sets": rf, "tokens_seen": report["tokens_seen"],
                    "size": "V3_B", "tag": tag, "deploy_dtype": "bfloat16", "expansion": ck.get("expansion") or {}}, tmp)
        os.replace(tmp, fp); report["final_ckpt"] = str(fp); report["final_bf16_deploy"] = str(fp)
    (ROOT / "perf_results" / f"psa_rotate_fp32_{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_status(state="done", val_loss=rf["mean"], tok_s=report["tok_s_train_only"], eta_sec=0)
    print("saved", ROOT / "perf_results" / f"psa_rotate_fp32_{tag}.json", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        try:
            sp = ROOT / "perf_results" / "psa_rotate_fp32_status.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8")); d.update(state="failed", updated_at=time.time())
                sp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        raise
