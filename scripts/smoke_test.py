# -*- coding: utf-8 -*-
"""MINIMO low-VRAM playbook — 30-second CPU smoke test (no data, no GPU, no downloads).

Checks:
 1) Bank rotation: full-model forward, only the active bank gets parameter gradients;
    frozen banks stay bit-exactly unchanged across steps (anti weight-decay leak audit).
 2) Function-preserving FFN width growth with zero_new > 0:
    - logits unchanged at expansion (down new columns = 0)
    - gate/up new rows are randomly initialized (NOT all zero)
    - after a few AdamW steps the new down columns are nonzero, and gate/up new rows
      also change (no permanent zero-gradient dead zone).
Run:  python scripts/smoke_test.py
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from model_v2 import ModelConfig, TrinityLM
from model_v3 import build_v3_state_dict, split_ffn_inplace, merge_ffn_inplace


def bank_map(model, n_banks=4):
    nl = len(model.blocks)
    bounds = [round(i * nl / n_banks) for i in range(n_banks + 1)]
    layer_bank = {l: bi for bi in range(n_banks) for l in range(bounds[bi], bounds[bi + 1])}
    banks = [[] for _ in range(n_banks)]
    for n, p in model.named_parameters():
        if n == "embed.weight":
            bi = 0
        elif n == "norm.weight":
            bi = n_banks - 1
        elif n.startswith("blocks."):
            bi = layer_bank[int(n.split(".")[1])]
        else:
            bi = 0
        banks[bi].append(p)
    ids = [id(p) for b in banks for p in b]
    assert len(ids) == len(set(ids)) == len(list(model.parameters())), "bank partition must cover each parameter once"
    return banks


def test_bank_rotation():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=64)
    model = TrinityLM(cfg).float().train()
    banks = bank_map(model, 4)
    all_params = [(n, p) for n, p in model.named_parameters()]
    opt = torch.optim.AdamW([{"params": [p for n, p in all_params if p.ndim >= 2 and "embed" not in n], "weight_decay": 0.1},
                             {"params": [p for n, p in all_params if not (p.ndim >= 2 and "embed" not in n)], "weight_decay": 0.0}],
                            lr=3e-3, foreach=False)
    x = torch.randint(0, cfg.vocab_size, (2, 17))
    y = torch.randint(0, cfg.vocab_size, (2, 17))
    audit_ok = True
    updated_per_bank = []
    for step, bi in enumerate([0, 1, 2, 3, 0]):
        active = {id(p) for p in banks[bi]}
        for _, p in all_params:
            p.requires_grad_(id(p) in active)
        pre_cpu = {n: p.detach().clone() for n, p in all_params}
        frozen_cpu = {n: pre_cpu[n] for n, p in all_params if id(p) not in active}
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        grads = [(n, p.grad) for n, p in all_params if id(p) not in active and p.grad is not None]
        assert len(grads) == 0, f"frozen param got grad: {grads[0][0]}"
        opt.step()
        for n, p in all_params:
            if id(p) not in active and not torch.equal(p.detach(), frozen_cpu[n]):
                audit_ok = False
        updated = sum(1 for n, p in all_params if id(p) in active and (p.detach() - pre_cpu[n]).abs().max() > 0)
        updated_per_bank.append(updated)
        assert torch.isfinite(loss).all()
    assert audit_ok, "frozen-bank bitwise audit failed"
    assert all(u > 0 for u in updated_per_bank), f"some bank param not updated: {updated_per_bank}"
    print(f"[PASS] bank rotation: frozen banks bitwise unchanged over steps; active updates {updated_per_bank}; loss={loss.item():.4f}")


def test_expand_zero_new():
    torch.manual_seed(1)
    base_cfg = ModelConfig(vocab_size=256, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=64)
    model0 = TrinityLM(base_cfg).float().eval()
    sd0 = {k: v.detach().clone() for k, v in model0.state_dict().items()}
    target_cfg = ModelConfig(vocab_size=256, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, ffn_hidden=288, max_seq_len=64)
    # old_h=128 -> new_h=288: extra=160, dup=128, zero_new=32 (>0)
    sd1 = build_v3_state_dict(sd0, base_cfg, target_cfg, split_ratio=0.25, verbose=False, new_init_std=0.02, new_init_seed=1234)
    model1 = TrinityLM(target_cfg).float()
    model1.load_state_dict(sd1, strict=True)
    x = torch.randint(0, base_cfg.vocab_size, (2, 16))
    def _logits(m, xx):
        o = m(xx)
        return o[0] if isinstance(o, tuple) else o
    with torch.no_grad():
        out0 = _logits(model0, x); out1 = _logits(model1, x)
    diff = (out0 - out1).abs().max().item()
    assert diff < 1e-4, f"expansion changed logits: max diff {diff}"
    # check init pattern of zero_new channels on every layer
    nz_checked = 0
    for l in range(base_cfg.n_layers):
        g0 = sd0[f"blocks.{l}.mlp.gate_proj.weight"]; u0 = sd0[f"blocks.{l}.mlp.up_proj.weight"]; d0 = sd0[f"blocks.{l}.mlp.down_proj.weight"]
        g1 = sd1[f"blocks.{l}.mlp.gate_proj.weight"]; u1 = sd1[f"blocks.{l}.mlp.up_proj.weight"]; d1 = sd1[f"blocks.{l}.mlp.down_proj.weight"]
        old_h = g0.shape[0]; new_h = g1.shape[0]; dup = min(new_h - old_h, old_h); z0 = old_h + dup
        assert z0 < new_h
        assert g1[z0:].abs().max() > 0 and u1[z0:].abs().max() > 0, "new gate/up rows are all zero (dead-zone bug)"
        assert d1[:, z0:].abs().max() == 0, "new down columns must be zero for function preservation"
        nz_checked += 1
    print(f"[PASS] expansion ffn {128}->{288} (zero_new=32): logits max diff {diff:.2e}; new gate/up random, down cols zero ({nz_checked} layers)")

    # train a few steps: new down cols should get gradient on step 1; gate/up new rows after step>=2
    torch.manual_seed(2)
    model1.train()
    opt = torch.optim.AdamW(model1.parameters(), lr=1e-3, foreach=False)
    y = torch.randint(0, base_cfg.vocab_size, (2, 16))
    zero_d = 64  # ffn hidden - 0
    z0 = 256     # old_h 128 + dup 128
    prev = {k: v.detach().clone() for k, v in model1.state_dict().items()}
    changed = {}
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        _, loss = model1(x, targets=y)
        loss.backward()
        opt.step()
        cur = model1.state_dict()
        d_new_changed = sum((cur[f"blocks.{l}.mlp.down_proj.weight"][:, z0:] - prev[f"blocks.{l}.mlp.down_proj.weight"][:, z0:]).abs().max().item() > 0 for l in range(base_cfg.n_layers))
        gu_new_changed = sum(((cur[f"blocks.{l}.mlp.gate_proj.weight"][z0:] - prev[f"blocks.{l}.mlp.gate_proj.weight"][z0:]).abs().max().item() > 0) or ((cur[f"blocks.{l}.mlp.up_proj.weight"][z0:] - prev[f"blocks.{l}.mlp.up_proj.weight"][z0:]).abs().max().item() > 0) for l in range(base_cfg.n_layers))
        changed[step + 1] = (d_new_changed, gu_new_changed)
        prev = {k: v.detach().clone() for k, v in cur.items()}
    total_new_d = torch.stack([model1.state_dict()[f"blocks.{l}.mlp.down_proj.weight"][:, z0:] for l in range(base_cfg.n_layers)])
    assert total_new_d.abs().max().item() > 0, "new down columns never learned (dead)"
    assert any(v[1] > 0 for v in changed.values()), "new gate/up rows never changed (dead)"
    print(f"[PASS] dead-zone check: new down cols changed/layer by step {changed}; new gate/up rows changed/layer {changed}")


def test_split_merge():
    torch.manual_seed(3)
    cfg = ModelConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=64)
    m = TrinityLM(cfg).float().eval()
    x = torch.randint(0, 256, (1, 12))
    def _logits(m, xx):
        o = m(xx)
        return o[0] if isinstance(o, tuple) else o
    with torch.no_grad():
        ref = _logits(m, x)
    split_ffn_inplace(m, 80)
    with torch.no_grad():
        mid = _logits(m, x)
    merge_ffn_inplace(m)
    with torch.no_grad():
        back = _logits(m, x)
    assert (mid - ref).abs().max() < 1e-5 and (back - ref).abs().max() < 1e-5
    print(f"[PASS] split/merge FFN outputs identical: {(mid-ref).abs().max():.2e}, {(back-ref).abs().max():.2e}")


if __name__ == "__main__":
    t0 = time.time()
    test_bank_rotation()
    test_expand_zero_new()
    test_split_merge()
    print(f"SMOKE OK in {time.time()-t0:.1f}s")
