"""MINIMO V3 指南 阶段 1：300M 上隔离训练策略（Full / Rotate / Domain / DomainJoint / RotateJoint）。

严格按 L:\\MINIMO_440M_PSA_Guide.md 实现：
- 同一 1B 基座（checkpoints/minimo_v2_300m_long/model_last.pt）重新加载
- v4_30m_clean 四域：daily_dialogue / emotion / literature / science，各域无放回抽块
- 统一 1220 步（4096 positions/步，共 4,997,120），seed=11；共享 915 步头
  Full 1220；Rotate 1220（915+305）；Domain 1220（915+305）；
  DomainJoint 从 Domain@915 分叉 305 步全参；RotateJoint 从 Rotate@915 分叉 305 步全参
- 24 层按 0-5 / 6-11 / 12-17 / 18-23 纵向分 4 块，embed 归首块（tied lm_head 不重复），final norm 归末块
- 每 8 步换数据域；Rotate 每步 active bank = 随机 4 排列的元素；Domain active bank = (domain+seed%4)%4
- FP32 主权重 + BF16 autocast，microbatch1×accum4，AdamW foreach=False，wd 0.1/0.0，betas(0.9,0.95)，eps1e-8，lr 3e-4 warmup50 cosine→0.1×
- 每 100 步 + 915 + 结束固定验证；结束做完整评估；逐步 JSONL、各组 CSV、冻结/更新审计、断点恢复 3 步验证
输出默认：L:\\MINIMO_PSA\\runs\\<run_id>\\（模型/优化器/日志/JSONL/CSV）；摘要 JSON 同时写 perf_results/psa_<run_id>.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from model_v2 import ModelConfig, TrinityLM, count_parameters  # noqa: E402

DATA_DIR = Path(r"F:\ai模型中文训练集\v4_30m_clean")
BASE_CKPT = ROOT / "checkpoints" / "minimo_v2_300m_long" / "model_last.pt"
DOMAIN_CATS = ["daily_dialogue", "emotion", "literature", "science"]
CAT_ORDER = ["daily_dialogue", "emotion", "literature", "science", "essay", "logic", "news_other"]


def sha1_file(p: Path, nbytes: int | None = None) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        if nbytes is None:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        else:
            h.update(f.read(nbytes))
    return h.hexdigest()


def make_plans(seed: int, steps: int):
    rng = np.random.default_rng(seed + 17000)
    rot = np.concatenate([rng.permutation(4) for _ in range((steps + 3) // 4)])[:steps]
    dom = np.tile(np.repeat(np.arange(4), 8), steps // 32)
    rem = steps % 32
    if rem:
        # 尾部不足 32 步时按领域均衡分配（1220 步 rem=4 → 0,1,2,3，与原行为一致；非 4 余数不再产生 >=4 的越界领域）
        dom = np.concatenate([dom, np.arange(rem) % 4])
    assert len(dom) == steps, (len(dom), steps)
    assert dom.min() >= 0 and dom.max() <= 3
    return rot.astype(np.int64), dom.astype(np.int64), ((dom + seed % 4) % 4).astype(np.int64)


def build_data(meta: dict, manifest: dict, steps: int, seed: int, seq: int, out_dir: Path):
    cats = manifest["categories"]
    order = CAT_ORDER
    total = int(manifest["total_tokens"])
    assert sum(int(cats[c]["actual_tokens"]) for c in order) == total
    offsets = {}
    acc = 0
    for c in order:
        offsets[c] = (acc, acc + int(cats[c]["actual_tokens"]))
        acc += int(cats[c]["actual_tokens"])
    dom_ranges = [(offsets[c][0], offsets[c][1]) for c in DOMAIN_CATS]
    rot_seq, dom_seq, dom_bank = make_plans(seed, steps)
    # 每域需要的样本数 = 该域步数 × 4
    counts = [int((dom_seq == d).sum()) * 4 for d in range(4)]
    dom_samples = []
    tail_drop = {}
    for d in range(4):
        s0, s1 = dom_ranges[d]
        L = s1 - s0
        n_starts = (L - (seq + 1)) // seq + 1
        if counts[d] > n_starts:
            raise ValueError(f"领域 {DOMAIN_CATS[d]} 需要 {counts[d]} 个无放回 blocks，但只有 {n_starts} 个（{L} tokens）；请扩大干净语料池或显式允许重复 epoch，不要静默重复")
        rng = np.random.default_rng(seed * 100 + d + 1)
        chosen = rng.choice(n_starts, size=counts[d], replace=False)
        rng.shuffle(chosen)
        starts = [s0 + int(k) * seq for k in chosen]
        dom_samples.append(starts)
        tail_drop[DOMAIN_CATS[d]] = {"domain_tokens": L, "blocks_available": int(n_starts),
                                     "blocks_used": counts[d], "used_tokens": counts[d] * seq,
                                     "sample_window": seq + 1, "tail_unused_tokens": L - int(chosen.max()) * seq - (seq + 1) if len(chosen) else L}
    ptr = [0, 0, 0, 0]
    sample_index = []  # [steps][4] -> (domain, start)
    for s in range(steps):
        d = int(dom_seq[s])
        row = []
        for m in range(4):
            row.append((d, dom_samples[d][ptr[d]]))
            ptr[d] += 1
        sample_index.append(row)
    assert ptr == counts
    np.save(out_dir / "sample_index.npy", np.array([[r[1] for r in row] for row in sample_index], dtype=np.int64))
    (out_dir / "sample_index.json").write_text(json.dumps({
        "steps": steps, "seq": seq, "samples_per_step": 4, "seed": seed,
        "note": "每步 4 个样本；row[step][micro] = (domain, token_start)；所有组/分支共用同一索引；禁止跨领域边界",
        "domains": {DOMAIN_CATS[i]: {"tokens": dom_ranges[i][1] - dom_ranges[i][0], "samples": counts[i], "tail": tail_drop[DOMAIN_CATS[i]]} for i in range(4)},
        "sample_index": [[[int(x[0]), int(x[1])] for x in row] for row in sample_index],
    }, ensure_ascii=False), encoding="utf-8")
    plan = {"seed": seed, "steps": steps, "dom_seq": dom_seq.tolist(), "dom_bank": dom_bank.tolist(),
            "rot": rot_seq.tolist()}
    (out_dir / "plans.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    return sample_index, dom_seq, rot_seq, dom_bank, dom_ranges, tail_drop


class FixedVal:
    """从 v4_clean val 固定抽取样本（与训练无关，所有组相同）。"""
    def __init__(self, data_dir: Path, meta: dict, seq: int, per_set: int, seed: int = 777):
        self.sets = {}
        self.small = []
        self.full = []
        for vs in meta.get("val_shards", []):
            key = vs.get("category") or vs["name"]
            t = torch.from_file(str(data_dir / vs["name"]), shared=False, size=int(vs["tokens"]), dtype=torch.int16)
            g = torch.Generator().manual_seed(seed)
            xs, ys = [], []
            for _ in range(per_set):
                off = int(torch.randint(0, max(1, t.numel() - seq - 2), (1,), generator=g).item())
                seg = t[off:off + seq + 1].to(torch.long)
                xs.append(seg[:-1]); ys.append(seg[1:])
            x = torch.stack(xs); y = torch.stack(ys)
            self.sets[key] = (x, y)
        self.keys = list(self.sets.keys())

    def batches(self, per_set: int):
        out = []
        for k in self.keys:
            x, y = self.sets[k]
            for i in range(0, per_set, 2):
                if i + 2 <= min(per_set, x.shape[0]):
                    out.append((k, x[i:i + 2], y[i:i + 2]))
        return out

    @torch.inference_mode()
    def eval(self, model, batches, dev, autocast_bf16=True):
        was = model.training
        model.eval()
        per = defaultdict(list)
        for k, x, y in batches:
            x = x.to(dev); y = y.to(dev)
            if autocast_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, targets=y)
            else:
                _, loss = model(x, targets=y)
            per[k].append(float(loss.item()))
        model.train(was)
        sets = {k: round(sum(v) / len(v), 5) for k, v in per.items()}
        mean = round(sum(sets.values()) / max(1, len(sets)), 5)
        return {"sets": sets, "mean": mean}


def build_banks(model):
    tied = model.lm_head.weight is model.embed.weight
    banks = [[], [], [], []]
    names = []
    for n, p in model.named_parameters():
        names.append(n)
        if n == "embed.weight":
            b = 0
        elif n == "norm.weight":
            b = 3
        elif n.startswith("blocks."):
            layer = int(n.split(".")[1])
            b = min(3, layer // 6)
        elif n == "lm_head.weight":
            b = 0 if tied else 3
        else:
            b = 0
        banks[b].append((n, p))
    uniq = {id(p) for _, p in sum(banks, [])}
    allp = {id(p) for _, p in model.named_parameters()}
    assert uniq == allp, "bank partition does not cover all unique parameters"
    assert len(names) == len(allp), "named_parameters 未去重"
    total = sum(p.numel() for _, p in model.named_parameters())
    info = {"tied_embed_lm_head": bool(tied), "lm_head_in_named_parameters": any(n == "lm_head.weight" for n in names),
            "banks": []}
    for i, b in enumerate(banks):
        n = sum(p.numel() for _, p in b)
        layers = sorted({int(nm.split(".")[1]) for nm, _ in b if nm.startswith("blocks.")})
        info["banks"].append({"bank": i, "params": int(n), "pct": round(100 * n / total, 2), "layers": layers,
                              "has_embed": any(nm == "embed.weight" for nm, _ in b),
                              "has_final_norm": any(nm == "norm.weight" for nm, _ in b)})
    return banks, info


def lr_at(step: int, lr_max: float, warmup: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return lr_max * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def make_optimizer(model, lr):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 and "embed" not in n else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), eps=1e-8, foreach=False)


def named_opt_state(optim, model):
    id2n = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for p, st in optim.state.items():
        n = id2n.get(id(p))
        if n is None:
            continue
        out[n] = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
    return out


def load_named_opt_state(optim, model, saved):
    n2p = {n: p for n, p in model.named_parameters()}
    cnt = 0
    for n, st in saved.items():
        p = n2p.get(n)
        if p is None:
            continue
        optim.state[p] = {k: (v.to(p.device) if torch.is_tensor(v) else v) for k, v in st.items()}
        cnt += 1
    return cnt


def set_requires_grad(banks, all_params, active_banks):
    if active_banks is None:
        for b in banks:
            for _, p in b:
                p.requires_grad_(True)
    else:
        for i, b in enumerate(banks):
            req = i in active_banks
            for _, p in b:
                p.requires_grad_(req)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="psa_s1_20261225")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--steps", type=int, default=1220)
    ap.add_argument("--head-steps", type=int, default=915)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--eval-per-set-small", type=int, default=4)   # 6 sets × 4 seq = 24 seq
    ap.add_argument("--eval-per-set-full", type=int, default=16)
    ap.add_argument("--out-root", default=r"L:\MINIMO_PSA\runs")
    ap.add_argument("--smoke", action="store_true", help="用 36/24/12 步快速验证实现")
    ap.add_argument("--groups", default="Full,Rotate,Domain,DomainJoint,RotateJoint")
    ap.add_argument("--skip-resume-check", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps = 36; args.head_steps = 24; args.eval_per_set_small = 2; args.eval_per_set_full = 2
        args.run_id = args.run_id + "_smoke"
    steps, head = args.steps, args.head_steps
    branch = steps - head
    assert steps % 32 == 4 and 0 < head < steps, (steps, head)
    run_dir = Path(args.out_root) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    t_start = time.time()

    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    sample_index, dom_seq, rot_seq, dom_bank, dom_ranges, tail_drop = build_data(meta, manifest, steps, args.seed, args.seq, run_dir)

    ck = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["cfg"])
    base_sha = sha1_file(BASE_CKPT)
    tok_sha = sha1_file(ROOT / "data" / "tokenizer_v2.json")
    v4_sha = sha1_file(DATA_DIR / "tr_00000.bin")
    print(f"base {BASE_CKPT} sha1={base_sha[:16]} step={ck.get('step')} tokens={ck.get('tokens_seen')} val={ck.get('val_loss')}", flush=True)

    # 载入全部 token 分片到内存（28M int16 = 56MB）
    shard_t = torch.from_file(str(DATA_DIR / "tr_00000.bin"), shared=False, size=int(meta["total_tokens"]), dtype=torch.int16)

    fval = FixedVal(DATA_DIR, meta, args.seq, max(args.eval_per_set_small, args.eval_per_set_full))
    batches_small = fval.batches(args.eval_per_set_small)
    batches_full = fval.batches(args.eval_per_set_full)
    print(f"fixed val: {len(batches_small)} small batches / {len(batches_full)} full batches across {fval.keys}", flush=True)

    def load_model_fp32():
        m = TrinityLM(cfg).to(dev, dtype=torch.float32)
        m.load_state_dict(ck["model"])
        m.train()
        return m

    # 模型/bank 信息（用临时模型）
    tmp_m = load_model_fp32()
    banks_tmp, bank_info = build_banks(tmp_m)
    total_params = count_parameters(tmp_m)["total"]
    print("bank info:", json.dumps(bank_info, ensure_ascii=False), flush=True)
    del tmp_m, banks_tmp
    torch.cuda.empty_cache()

    eval_steps = sorted(set([s for s in range(100, steps + 1, 100) if s > 0] + ([head] if 0 < head < steps else []) + [steps]))
    all_reports = {"run_id": args.run_id, "args": vars(args), "base": {"path": str(BASE_CKPT), "sha1": base_sha, "tokenizer_sha1": tok_sha, "v4_sha1": v4_sha},
                   "bank_info": bank_info, "plans": {"seed": args.seed, "steps": steps, "head_steps": head, "domain_schedule": dom_seq.tolist(), "dom_bank": dom_bank.tolist(), "rot": rot_seq.tolist()},
                   "fixed_val": {"sets": fval.keys, "small_batches": len(batches_small), "full_batches": len(batches_full), "per_set_small": args.eval_per_set_small, "per_set_full": args.eval_per_set_full},
                   "groups": {}}
    precision = {"master": "fp32", "autocast": "bfloat16", "batch": args.batch, "accum": args.accum, "seq": args.seq,
                 "optimizer": "AdamW foreach=False betas(0.9,0.95) eps1e-8 wd0.1/0.0", "lr": args.lr, "warmup": args.warmup,
                 "min_lr_ratio": args.min_lr_ratio, "total_steps_for_lr": steps}
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    all_reports["precision"] = precision

    # ---- 实时状态：让 iOS 训练室 hero 卡片 / 任务队列卡片同步显示 ----
    total_planned = 0
    if "Full" in groups: total_planned += steps
    if "Rotate" in groups or "RotateJoint" in groups: total_planned += steps
    if "Domain" in groups or "DomainJoint" in groups: total_planned += steps
    if "DomainJoint" in groups: total_planned += branch
    if "RotateJoint" in groups: total_planned += branch
    status_dir = ROOT / "checkpoints" / f"psa_{args.run_id}"
    status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / "status.json"
    status_pub = ROOT / "perf_results" / "psa_stage1_status.json"
    global_counter = [0]
    status_state = {"pid": os.getpid(), "state": "training",
                    "project": f"MINIMO PSA 阶段1 · 300M 策略对照（{args.run_id}）",
                    "step": 0, "total_steps": total_planned, "loss": None, "tok_s": 0.0, "lr": 0.0,
                    "val_loss": None, "tokens_seen": 0, "tokens_target": total_planned * args.batch * args.accum * args.seq,
                    "size": "300M", "params": total_params, "group": "", "group_step": 0, "group_total": 0,
                    "run_id": args.run_id, "started_at": time.time(), "updated_at": time.time()}

    def _safe_write(path, txt):
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(txt, encoding="utf-8")
        except Exception:
            pass
        for _ in range(12):
            try:
                os.replace(tmp, path); return
            except PermissionError:
                time.sleep(0.05)
            except Exception:
                break
        try:
            path.write_text(txt, encoding="utf-8")   # 最后兜底：非原子直接写（Windows 读者占用时）
        except Exception:
            pass

    def write_status(**kw):
        status_state.update(kw)
        status_state["updated_at"] = time.time()
        txt = json.dumps(status_state, ensure_ascii=False)
        _safe_write(status_path, txt)
        _safe_write(status_pub, txt)

    write_status(state="training")

    # 审计步：每组首个 4 步（保证每个 bank 首激活都覆盖）+ 变化边界 + head 前后 + 最后
    def audit_steps_for(mode, start, end):
        s = {x for x in (0, head - 1, head, head + 1, end - 1) if start <= x < end}
        if mode in ("rotate", "domain"):
            seq = rot_seq if mode == "rotate" else dom_bank
            first = {}
            for st in range(start, end):
                b = int(seq[st])
                if b not in first:
                    first[b] = st
            s.update(first.values())
            prev = None; cnt = 0
            for st in range(start, end):
                b = int(seq[st])
                if prev is not None and b != prev:
                    s.add(st); cnt += 1
                    if cnt >= 4:
                        break
                prev = b
        return sorted(s)

    def run_segment(tag, mode, start, end, init_ckpt=None, save_heads=False):
        """mode: full / rotate / domain. init_ckpt: path to full-state ckpt whose step == start."""
        print(f"\n=== [{tag}] mode={mode} steps {start}->{end} ===", flush=True)
        model = load_model_fp32()
        optim = make_optimizer(model, args.lr)
        banks, binfo = build_banks(model)
        loaded_opt = 0
        if init_ckpt is not None:
            hck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            assert int(hck["step"]) == start, (hck["step"], start)
            sd = model.state_dict()
            for k, v in hck["master_fp32"].items():
                sd[k].copy_(v.to(dev))
            loaded_opt = load_named_opt_state(optim, model, hck["optimizer_named"])
            print(f"[{tag}] restored from {init_ckpt}: master keys {len(hck['master_fp32'])} opt tensors {loaded_opt}", flush=True)
        # 初始 requires_grad：全 True 便于建 optim（已在 make_optimizer 前建了）
        all_named = [(n, p) for n, p in model.named_parameters()]
        id2bank = {}
        for bi, b in enumerate(banks):
            for n, p in b:
                id2bank[id(p)] = bi
        for _, p in all_named:
            p.requires_grad_(True)

        jsonl_path = run_dir / f"{tag}_steps.jsonl"
        if jsonl_path.exists():
            jsonl_path.unlink()
        jf = jsonl_path.open("w", encoding="utf-8")
        report = {"tag": tag, "mode": mode, "start_step": start, "end_step": end, "loaded_opt_tensors": loaded_opt,
                  "audits": [], "evals": [], "losses": [], "train_time_s": 0.0, "peak_alloc_mb": 0.0,
                  "audit_steps": audit_steps_for(mode, start, end)}
        torch.cuda.reset_peak_memory_stats()
        train_time = 0.0
        last_bank_set = None
        act_counts = np.zeros((4, 4), dtype=np.int64)  # domain x bank
        losses_all = {}
        for st in range(start, end):
            step_t0 = time.perf_counter()
            lr = lr_at(st, args.lr, args.warmup, steps, args.min_lr_ratio)
            for g in optim.param_groups:
                g["lr"] = lr
            dom = int(dom_seq[st])
            if mode == "full":
                active_set = None; active_desc = "all"
            elif mode == "rotate":
                b = int(rot_seq[st]); active_set = {b}; active_desc = b
            else:
                b = int(dom_bank[st]); active_set = {b}; active_desc = b
            # set requires_grad
            if active_set is None:
                for _, p in all_named:
                    p.requires_grad_(True)
                act_counts[dom, :] += 1
            else:
                for n, p in all_named:
                    p.requires_grad_(id2bank[id(p)] in active_set)
                act_counts[dom, active_desc] += 1
            optim.zero_grad(set_to_none=True)
            audit_now = (st in report["audit_steps"]) and (not args.no_audit)
            frozen_before_cpu = None; active_before_cpu = None; frozen_names = None
            if audit_now:
                # 审计用 CPU 侧副本，避免在 GPU 克隆整网造成显存峰值/换页（指南要求）
                frozen_names = set(n for n, p in all_named if not p.requires_grad)
                frozen_before_cpu = {n: p.detach().to("cpu", copy=True) for n, p in all_named if not p.requires_grad}
                active_before_cpu = {n: p.detach().to("cpu", copy=True) for n, p in all_named if p.requires_grad}
            loss_t = torch.zeros((), device=dev, dtype=torch.float32)
            for mi in range(args.accum):
                d_dom, off = sample_index[st][mi]
                assert d_dom == dom
                seg = shard_t[off:off + args.seq + 1].to(torch.long)
                x = seg[:-1].unsqueeze(0).to(dev); y = seg[1:].unsqueeze(0).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, targets=y)
                (loss / args.accum).backward()
                loss_t = loss_t + loss.detach().float() / args.accum
            active_grads = [p for _, p in all_named if p.requires_grad and p.grad is not None]
            layer_gn = {}
            if audit_now:
                for n, p in all_named:
                    if p.requires_grad and p.grad is not None:
                        layer_gn[n] = float(p.grad.float().norm().item())
            gn = torch.nn.utils.clip_grad_norm_(active_grads, 1.0)
            optim.step()
            train_time += time.perf_counter() - step_t0
            cur_loss = float(loss_t.item())
            losses_all[st] = cur_loss
            report["losses"].append(round(cur_loss, 5))
            # audit after step
            if audit_now:
                frozen_ok = True; active_updated = 0; active_checked = 0; nonfinite = 0; upd_norms = {}
                for n, p in all_named:
                    if n in frozen_names:
                        if not torch.equal(p.detach().to("cpu"), frozen_before_cpu[n]):
                            frozen_ok = False
                    else:
                        if n in active_before_cpu:
                            active_checked += 1
                            dlt = p.detach().to("cpu") - active_before_cpu[n]
                            if dlt.abs().max().item() > 0:
                                active_updated += 1
                            if not torch.isfinite(p.detach()).all():
                                nonfinite += 1
                            upd_norms[n] = float(dlt.float().norm().item())
                report["audits"].append({"step": st + 1, "active": active_desc, "domain": dom,
                                         "frozen_bitwise_unchanged": bool(frozen_ok), "active_checked": active_checked,
                                         "active_updated": active_updated, "nonfinite_params": nonfinite,
                                         "grad_norm_total": round(float(gn), 4)})
                del frozen_before_cpu, active_before_cpu
            step_done = st + 1
            rec = {"group": tag, "step": step_done, "step_index": st, "domain": dom, "active_bank": active_desc,
                   "loss": round(cur_loss, 6), "grad_norm": round(float(gn), 4), "lr": round(lr, 8),
                   "train_time_s": round(train_time, 2)}
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n"); jf.flush()
            global_counter[0] += 1
            gstep = global_counter[0]
            write_status(step=gstep, group=tag, group_step=step_done, group_total=end - start,
                         loss=round(cur_loss, 4), lr=round(lr, 6),
                         tok_s=round(gstep * args.batch * args.accum * args.seq / max(1e-6, time.time() - t_start), 1),
                         tokens_seen=gstep * args.batch * args.accum * args.seq)
            # eval milestones
            if step_done in eval_steps and step_done in set(range(100, steps + 1, 100)) | {head, steps}:
                if step_done in set(range(100, steps + 1, 100)) | {head, steps}:
                    r = fval.eval(model, batches_small, dev, autocast_bf16=True)
                    ev = {"step": step_done, "tokens_seen": step_done * args.batch * args.accum * args.seq,
                          "train_time_s": round(train_time, 1), "val_mean": r["mean"], "val_sets": r["sets"],
                          "type": "fixed"}
                    report["evals"].append(ev)
                    write_status(val_loss=r["mean"])
                    print(f"[{tag}] eval step {step_done}: mean={r['mean']} sets={r['sets']} (train {train_time:.0f}s)", flush=True)
            if save_heads and step_done == head:
                hp = run_dir / f"{tag}_{head}_fullstate.pt"
                tmp = hp.with_suffix(".tmp")
                torch.save({"master_fp32": {n: p.detach().cpu() for n, p in model.named_parameters()},
                            "optimizer_named": named_opt_state(optim, model),
                            "step": step_done, "tag": tag, "mode": mode, "cfg": cfg.to_dict(),
                            "stats": {"train_time_s": train_time, "losses": {str(k): v for k, v in losses_all.items()},
                                      "evals": report["evals"], "audits": report["audits"], "act_counts": act_counts.tolist()},
                            "plans_seed": args.seed}, tmp)
                os.replace(tmp, hp)
                print(f"[{tag}] saved HEAD full state at step {step_done}: {hp} {hp.stat().st_size/1e6:.0f}MB", flush=True)
            if st % 25 == 0 or st == end - 1:
                tps = (st - start + 1) * args.batch * args.accum * args.seq / max(1e-6, train_time)
                print(f"[{tag}] step {step_done}/{end} loss={cur_loss:.4f} gn={float(gn):.3f} lr={lr:.2e} {tps:.0f} tok/s t={train_time:.0f}s", flush=True)
        jf.close()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        report["train_time_s"] = round(train_time, 1)
        report["wall_s"] = round(time.time() - t_start, 1)
        report["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        report["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
        report["act_counts_domain_x_bank"] = act_counts.tolist()
        report["tokens_seen"] = (end - start) * args.batch * args.accum * args.seq
        report["tok_s_train_only"] = round(report["tokens_seen"] / max(1e-6, train_time), 1)
        # final full eval
        rf = fval.eval(model, batches_full, dev, autocast_bf16=True)
        report["final_full_eval"] = rf
        print(f"[{tag}] FINAL full eval: {rf}", flush=True)
        # per-group CSV
        with (run_dir / f"{tag}_evals.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "tokens_seen", "train_time_s", "val_mean"] + [f"val_{k}" for k in fval.keys])
            for ev in report["evals"]:
                w.writerow([ev["step"], ev["tokens_seen"], ev["train_time_s"], ev["val_mean"]] + [ev["val_sets"].get(k, "") for k in fval.keys])
            w.writerow([end, report["tokens_seen"], report["train_time_s"], rf["mean"]] + [rf["sets"].get(k, "") for k in fval.keys])
        # save final standard bf16 model (兼容 SFT/推理)
        if not args.smoke:
            fp = run_dir / f"{tag}_final_bf16.pt"
            tmp = fp.with_suffix(".tmp")
            torch.save({"model": {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()},
                        "cfg": cfg.to_dict(), "step": end, "loss": report["losses"][-1] if report["losses"] else None,
                        "val_sets": rf, "tokens_seen": report["tokens_seen"], "size": "300M", "run_id": args.run_id,
                        "group": tag, "mode": mode, "precision": precision, "bank_info": bank_info}, tmp)
            os.replace(tmp, fp)
            print(f"[{tag}] saved final model {fp}", flush=True)
        del model, optim
        torch.cuda.empty_cache()
        return report, losses_all

    def verify_resume(head_path, mode, continuous_losses):
        """加载 head fullstate，在全新模型/优化器上跑 3 步，与不间断运行对应步 loss 比较。"""
        hck = torch.load(head_path, map_location="cpu", weights_only=False)
        model = load_model_fp32(); optim = make_optimizer(model, args.lr)
        banks, _ = build_banks(model)
        sd = model.state_dict()
        for k, v in hck["master_fp32"].items():
            sd[k].copy_(v.to(dev))
        load_named_opt_state(optim, model, hck["optimizer_named"])
        id2bank = {id(p): bi for bi, b in enumerate(banks) for _, p in b}
        all_named = list(model.named_parameters())
        res = {"head": str(head_path), "mode": mode, "steps": [], "all_match": True}
        start = int(hck["step"])
        for st in range(start, start + 3):
            lr = lr_at(st, args.lr, args.warmup, steps, args.min_lr_ratio)
            for g in optim.param_groups:
                g["lr"] = lr
            dom = int(dom_seq[st])
            if mode == "rotate":
                active_set = {int(rot_seq[st])}; active_desc = int(rot_seq[st])
            else:
                active_set = {int(dom_bank[st])}; active_desc = int(dom_bank[st])
            for n, p in all_named:
                p.requires_grad_(id2bank[id(p)] in active_set)
            optim.zero_grad(set_to_none=True)
            loss_t = torch.zeros((), device=dev, dtype=torch.float32)
            for mi in range(args.accum):
                d, off = sample_index[st][mi]
                seg = shard_t[off:off + args.seq + 1].to(torch.long)
                x = seg[:-1].unsqueeze(0).to(dev); y = seg[1:].unsqueeze(0).to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, targets=y)
                (loss / args.accum).backward()
                loss_t = loss_t + loss.detach().float() / args.accum
            torch.nn.utils.clip_grad_norm_([p for _, p in all_named if p.requires_grad and p.grad is not None], 1.0)
            optim.step()
            l = float(loss_t.item())
            ref = continuous_losses.get(st)
            diff = abs(l - ref) if ref is not None else None
            ok = ref is not None and diff < 1e-3   # 3 步内允许 GPU 非确定性浮点误差 (<1e-3)；样本/激活块严格一致
            res["steps"].append({"step_index": st, "domain": dom, "active": active_desc, "loss_resumed": round(l, 6),
                                 "loss_continuous": round(ref, 6) if ref is not None else None,
                                 "abs_diff": round(diff, 8) if diff is not None else None, "match": bool(ok)})
            res["all_match"] = res["all_match"] and ok
        del model, optim
        torch.cuda.empty_cache()
        print(f"[resume-check {mode}] {res['steps']} all_match={res['all_match']}", flush=True)
        return res

    reports = {}
    cont_losses = {}
    # Full
    if "Full" in groups:
        rep, _ = run_segment("Full", "full", 0, steps)
        reports["Full"] = rep
    # Rotate
    if "Rotate" in groups or "RotateJoint" in groups:
        rep, losses = run_segment("Rotate", "rotate", 0, steps, save_heads=True)
        reports["Rotate"] = rep; cont_losses["Rotate"] = losses
    # Domain
    if "Domain" in groups or "DomainJoint" in groups:
        rep, losses = run_segment("Domain", "domain", 0, steps, save_heads=True)
        reports["Domain"] = rep; cont_losses["Domain"] = losses
    # Joint branches
    if "DomainJoint" in groups:
        hp = run_dir / f"Domain_{head}_fullstate.pt"
        rep, _ = run_segment("DomainJoint", "full", head, steps, init_ckpt=hp)
        reports["DomainJoint"] = rep
    if "RotateJoint" in groups:
        hp = run_dir / f"Rotate_{head}_fullstate.pt"
        rep, _ = run_segment("RotateJoint", "full", head, steps, init_ckpt=hp)
        reports["RotateJoint"] = rep
    if not args.skip_resume_check:
        all_reports["resume_checks"] = {}
        if "Rotate" in cont_losses:
            all_reports["resume_checks"]["Rotate"] = verify_resume(run_dir / f"Rotate_{head}_fullstate.pt", "rotate", cont_losses["Rotate"])
        if "Domain" in cont_losses:
            all_reports["resume_checks"]["Domain"] = verify_resume(run_dir / f"Domain_{head}_fullstate.pt", "domain", cont_losses["Domain"])

    all_reports["groups"] = reports
    all_reports["build_fixed_val"] = {"sets": fval.keys}
    all_reports["elapsed_s"] = round(time.time() - t_start, 1)
    (run_dir / "stage1_summary.json").write_text(json.dumps(all_reports, ensure_ascii=False, indent=1), encoding="utf-8")
    # summary table
    csv_path = run_dir / "stage1_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "mode", "steps", "train_time_s", "tok_s_train_only", "peak_alloc_mb", "final_val_mean"] +
                   [f"final_val_{k}" for k in fval.keys] + ["eval915_mean", "eval1000_mean", "eval1220_mean"])
        for g, r in reports.items():
            ev = {e["step"]: e["val_mean"] for e in r["evals"]}
            w.writerow([g, r["mode"], r["end_step"] - r["start_step"], r["train_time_s"], r["tok_s_train_only"],
                        r["peak_alloc_mb"], r["final_full_eval"]["mean"]] +
                       [r["final_full_eval"]["sets"].get(k, "") for k in fval.keys] +
                       [ev.get(915, ""), ev.get(1000, ""), ev.get(steps, "")])
    print("\n=== STAGE 1 SUMMARY ===", flush=True)
    for g, r in reports.items():
        ev = {e["step"]: e["val_mean"] for e in r["evals"]}
        print(f"{g:12s} train_s={r['train_time_s']:7.1f} tok/s={r['tok_s_train_only']:8.1f} peak={r['peak_alloc_mb']:5.0f}MB "
              f"val915={ev.get(915,'-')} val1000={ev.get(1000,'-')} final_mean={r['final_full_eval']['mean']} final={r['final_full_eval']['sets']}", flush=True)
    print("saved", run_dir / "stage1_summary.json", csv_path, flush=True)
    # 同步一份摘要到 perf_results（小文件）
    (ROOT / "perf_results" / f"psa_stage1_{args.run_id}.json").write_text(json.dumps(all_reports, ensure_ascii=False, indent=1), encoding="utf-8")
    last_mean = None
    for _, r in reports.items():
        last_mean = r.get("final_full_eval", {}).get("mean", last_mean)
    write_status(state="done", val_loss=last_mean, tok_s=0.0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        try:
            sp = ROOT / "perf_results" / "psa_stage1_status.json"
            if sp.exists():
                d = json.loads(sp.read_text(encoding="utf-8"))
                d.update(state="failed", updated_at=time.time())
                sp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
                cp = ROOT / "checkpoints" / f"psa_{d.get('run_id','run')}" / "status.json"
                cp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        raise
