"""MINIMO V3 模型工具：函数保持型 FFN 扩容（SwiGLU 通道复制 + 贡献拆分）、
新增层恒等初始化、以及可分阶段训练的物理拆分 FFN（SplitSwiGLU）。

合并后的模型就是标准 model_v2.TrinityLM，state_dict 键名与 V2 完全一致，
eval / infer_cuda 等现有部署代码不需要改。

数学约定（SwiGLU y = down( silu(gate(x)) * up(x) )）：
  复制每个旧通道 i -> 旧通道 i（保留 r 倍 down 权重）+ 新通道 i（继承 1-r 倍 down 权重）
  y_new = r*W_old*f(x) + (1-r)*W_old*f(x) = W_old*f(x) = y_old   （r + (1-r) = 1）
新增通道的顺序：前 hidden_old 通道=旧通道副本；后段 zero_new=extra-dup 通道：gate/up 随机小初始化、down 新列为 0（函数保持且避免零梯度死区）
（V3_C 里 FFN 扩容部分；GPT 方案 B 的 2816->4864 正好是 2816 旧 + 2048 复制）。

新增 Transformer 层（V3_C +4 层）：复制相邻层（前一层），并把 o_proj / down_proj 置零，
使整个 block 在初始化时是严格恒等映射 x -> x。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v2 import ModelConfig, TrinityLM, SwiGLU, Block, count_parameters


# ----------------------------------------------------------------------------
# 物理拆分 FFN：branch A = 原有通道（可冻结），branch B = 新增通道（正常训练）
# ----------------------------------------------------------------------------
class SplitSwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_a: int, hidden_b: int):
        super().__init__()
        self.d_model = d_model
        self.hidden_a = hidden_a
        self.hidden_b = hidden_b
        self.gate_a = nn.Linear(d_model, hidden_a, bias=False)
        self.up_a = nn.Linear(d_model, hidden_a, bias=False)
        self.down_a = nn.Linear(hidden_a, d_model, bias=False)
        self.gate_b = nn.Linear(d_model, hidden_b, bias=False)
        self.up_b = nn.Linear(d_model, hidden_b, bias=False)
        self.down_b = nn.Linear(hidden_b, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ya = self.down_a(F.silu(self.gate_a(x)) * self.up_a(x))
        yb = self.down_b(F.silu(self.gate_b(x)) * self.up_b(x))
        return ya + yb

    @classmethod
    def from_mlp(cls, mlp: SwiGLU, hidden_a: int) -> "SplitSwiGLU":
        g, u, d = mlp.gate_proj, mlp.up_proj, mlp.down_proj
        ha = hidden_a
        hb = g.out_features - ha
        assert hb > 0, (g.out_features, ha)
        m = cls(g.in_features, ha, hb)
        dev, dt = g.weight.device, g.weight.dtype
        with torch.no_grad():
            m.gate_a.weight.copy_(g.weight[:ha])
            m.up_a.weight.copy_(u.weight[:ha])
            m.down_a.weight.copy_(d.weight[:, :ha])
            m.gate_b.weight.copy_(g.weight[ha:])
            m.up_b.weight.copy_(u.weight[ha:])
            m.down_b.weight.copy_(d.weight[:, ha:])
        if dev.type != "cpu" or dt != torch.float32:
            m.to(device=dev, dtype=dt)
        return m

    def to_mlp(self) -> SwiGLU:
        mlp = SwiGLU(self.d_model, self.hidden_a + self.hidden_b)
        dev, dt = self.gate_a.weight.device, self.gate_a.weight.dtype
        mlp.to(device=dev, dtype=dt)
        with torch.no_grad():
            mlp.gate_proj.weight.copy_(torch.cat([self.gate_a.weight, self.gate_b.weight], dim=0))
            mlp.up_proj.weight.copy_(torch.cat([self.up_a.weight, self.up_b.weight], dim=0))
            mlp.down_proj.weight.copy_(torch.cat([self.down_a.weight, self.down_b.weight], dim=1))
        return mlp


def split_ffn_inplace(model: TrinityLM, hidden_a: int, layers: Optional[List[int]] = None) -> List[SplitSwiGLU]:
    """把指定层（默认全部）的 mlp 换成物理拆分的 SplitSwiGLU，权重无损搬移。"""
    out = []
    for i, blk in enumerate(model.blocks):
        if layers is not None and i not in layers:
            continue
        if isinstance(blk.mlp, SplitSwiGLU):
            continue
        blk.mlp = SplitSwiGLU.from_mlp(blk.mlp, hidden_a)
        out.append(blk.mlp)
    return out


def merge_ffn_inplace(model: TrinityLM) -> TrinityLM:
    """把所有 SplitSwiGLU 合并回标准 SwiGLU（部署时使用，state_dict 键名恢复标准）。"""
    for blk in model.blocks:
        if isinstance(blk.mlp, SplitSwiGLU):
            blk.mlp = blk.mlp.to_mlp()
    return model


# ----------------------------------------------------------------------------
# 函数保持型扩容：V2 300M -> V3_B / V3_C
# ----------------------------------------------------------------------------
def _expand_ffn_state(sd: dict, prefix: str, old_h: int, new_h: int, split_ratio: float,
                      r_vec: Optional[torch.Tensor] = None,
                      zero_new_init_std: float = 0.02, zero_new_seed: int = 1234):
    """按拆分比例把一层 FFN 的权重从 old_h 扩到 new_h（复制前 old_h 通道）。

    r_vec: 可选 [dup] 每通道拆分比例（对称性破坏初始化）。给定时用残差法：
      old = bf16(r_i * w_i)，new = bf16(w_i - old)  (在 fp32 中算)，使 old+new 尽量接近 w_i。
    """
    g = sd[prefix + "gate_proj.weight"]          # [old_h, d]
    u = sd[prefix + "up_proj.weight"]
    d = sd[prefix + "down_proj.weight"]          # [d, old_h]
    extra = new_h - old_h
    assert extra >= 0
    dup = min(extra, old_h)                  # 复制的旧通道数（前 dup 个旧通道）
    zero_new = extra - dup                   # 剩余零初始化通道（本次两方案均为 0）
    # 布局：[旧通道 0..old_h-1] [复制通道 0..dup-1] [零初始化通道]
    # 被复制通道：旧通道 down 列乘 r，新通道 down 列 = (1-r)*旧列（或残差法），gate/up 相同 -> 输出和不变
    # 未被复制通道：权重原样保留
    # zero_new 通道：gate/up 随机小初始化（打破对称），仅 down 新列为 0。
    # 旧实现把 gate/up/down 全置 0 会造成死区：silu(0)*0=0 且 down 列=0 -> 该通道梯度永远为 0。
    # 现在 down 列仍为 0 -> 函数输出精确保持；第 1 步 down 新列即有非零梯度，随后 gate/up 也能获得梯度。
    if zero_new > 0:
        gg = torch.Generator().manual_seed(int(zero_new_seed))
        ug = torch.Generator().manual_seed(int(zero_new_seed) + 7919)
        g_zero = (torch.randn(zero_new, g.shape[1], generator=gg, dtype=torch.float32) * float(zero_new_init_std)).to(dtype=g.dtype, device=g.device)
        u_zero = (torch.randn(zero_new, u.shape[1], generator=ug, dtype=torch.float32) * float(zero_new_init_std)).to(dtype=u.dtype, device=u.device)
    else:
        g_zero = torch.zeros(0, g.shape[1], dtype=g.dtype, device=g.device)
        u_zero = torch.zeros(0, u.shape[1], dtype=u.dtype, device=u.device)
    g_new = torch.cat([g, g[:dup], g_zero], dim=0)
    u_new = torch.cat([u, u[:dup], u_zero], dim=0)
    if r_vec is None:
        r = split_ratio
        d_old = d.clone()
        d_old[:, :dup] *= r
        new_cols = d[:, :dup] * (1.0 - r)
    else:
        rv = r_vec.to(dtype=torch.float32).view(1, dup)
        wf = d[:, :dup].float()
        d_old = d.clone()
        old_b = (wf * rv).to(d.dtype)
        new_b = (wf - old_b.float()).to(d.dtype)
        d_old[:, :dup] = old_b
        new_cols = new_b
    d_new_cols = torch.cat([d_old, new_cols,
                            torch.zeros(d.shape[0], zero_new, dtype=d.dtype, device=d.device)], dim=1)
    assert g_new.shape[0] == new_h and d_new_cols.shape[1] == new_h
    return g_new, u_new, d_new_cols


def build_v3_state_dict(v2_sd: Dict[str, torch.Tensor], base_cfg: ModelConfig, target_cfg: ModelConfig,
                        split_ratio: float = 0.25, new_layer_sd: Optional[Dict[str, torch.Tensor]] = None,
                        verbose: bool = True, sym_break: bool = False,
                        sym_range: tuple = (0.35, 0.65), sym_seed: int = 1234,
                        init_mode: str = "split", new_init_std: float = 0.02,
                        new_init_seed: int = 1234) -> Dict[str, torch.Tensor]:
    """返回可直接 load 到标准 TrinityLM(target_cfg) 的 state_dict。

    - 层数不变（V3_B）：逐层映射，FFN 用复制+贡献拆分扩到 new_ffn。
    - 层数增加（V3_C）：在均匀位置插入 add_layers 个新层，每个新层复制它前面的旧层，
      然后 o_proj / down_proj 置零（严格恒等初始化）。
    - new_layer_sd：可选，用外部权重初始化新增层（默认复制前一层）。
    - init_mode="new"（指南首选）：旧 gate/up/down 原样复制到旧通道；新增 gate/up 独立随机
      N(0, new_init_std)；新增 down 全零（新分支初始输出 0，函数保持）；各层种子 new_init_seed+层号。
    """
    assert init_mode in ("split", "new")
    if init_mode == "new":
        sym_break = False
    old_h, new_h = base_cfg.ffn_hidden, target_cfg.ffn_hidden
    assert target_cfg.d_model == base_cfg.d_model and target_cfg.n_heads == base_cfg.n_heads
    assert target_cfg.n_kv_heads == base_cfg.n_kv_heads and target_cfg.vocab_size == base_cfg.vocab_size
    old_L, new_L = base_cfg.n_layers, target_cfg.n_layers
    add = new_L - old_L
    assert add >= 0
    # 新层插入位置（在旧层索引之后）：均匀分布。例如 24->28 插在 5,11,17,23 之后
    insert_after = set()
    if add:
        step = old_L / add
        insert_after = {min(old_L - 1, int(round(step * (k + 1))) - 1) for k in range(add)}
        # 若取整重复则顺延
        while len(insert_after) < add:
            for i in range(old_L):
                if i not in insert_after:
                    insert_after.add(i)
                    break
    sd: Dict[str, torch.Tensor] = {}
    sd["embed.weight"] = v2_sd["embed.weight"].clone()
    # tied embedding: TrinityLM.state_dict() 里 lm_head.weight 与 embed.weight 同值
    sd["lm_head.weight"] = v2_sd["embed.weight"].clone()
    sd["norm.weight"] = v2_sd["norm.weight"].clone()

    def copy_attn_norm(src_pref: str, dst_pref: str):
        for k in ("attn_norm.weight", "mlp_norm.weight",
                  "attn.q_norm.weight", "attn.k_norm.weight",
                  "attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight", "attn.o_proj.weight"):
            sd[dst_pref + k] = v2_sd[src_pref + k].clone()

    new_idx = 0
    for oi in range(old_L):
        p_old = f"blocks.{oi}."
        # 该旧层在新模型中的下标
        ni = oi + sum(1 for x in insert_after if x < oi)
        p_new = f"blocks.{ni}."
        copy_attn_norm(p_old, p_new)
        r_vec = None
        if sym_break:
            dup = min(new_h - old_h, old_h)
            gg = torch.Generator().manual_seed(sym_seed + oi)
            r_vec = torch.empty(dup, dtype=torch.float32).uniform_(sym_range[0], sym_range[1], generator=gg)
        g, u, d = _expand_ffn_state(v2_sd, p_old + "mlp.", old_h, new_h, split_ratio, r_vec=r_vec, zero_new_init_std=new_init_std, zero_new_seed=new_init_seed + oi)
        if init_mode == "new":
            extra = new_h - old_h
            g_old = v2_sd[p_old + "mlp.gate_proj.weight"]; u_old = v2_sd[p_old + "mlp.up_proj.weight"]
            d_old = v2_sd[p_old + "mlp.down_proj.weight"]
            gg = torch.Generator().manual_seed(new_init_seed + oi)
            g_rand = (torch.randn(extra, g_old.shape[1], generator=gg) * new_init_std).to(g_old.dtype)
            u_rand = (torch.randn(extra, u_old.shape[1], generator=gg) * new_init_std).to(u_old.dtype)
            g = torch.cat([g_old, g_rand], dim=0)
            u = torch.cat([u_old, u_rand], dim=0)
            d = torch.cat([d_old, torch.zeros(d_old.shape[0], extra, dtype=d_old.dtype, device=d_old.device)], dim=1)
        sd[p_new + "mlp.gate_proj.weight"] = g
        sd[p_new + "mlp.up_proj.weight"] = u
        sd[p_new + "mlp.down_proj.weight"] = d
        if oi in insert_after:
            p_add = f"blocks.{ni + 1}."
            if new_layer_sd is not None:
                # 外部权重（键按标准 block 命名）
                for k in ("attn_norm.weight", "mlp_norm.weight",
                          "attn.q_norm.weight", "attn.k_norm.weight",
                          "attn.q_proj.weight", "attn.k_proj.weight",
                          "attn.v_proj.weight", "attn.o_proj.weight",
                          "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                    sd[p_add + k] = new_layer_sd[k].clone()
            else:
                copy_attn_norm(p_old, p_add)
                sd[p_add + "mlp.gate_proj.weight"] = g.clone()
                sd[p_add + "mlp.up_proj.weight"] = u.clone()
                sd[p_add + "mlp.down_proj.weight"] = torch.zeros_like(d)
                # 恒等初始化：注意这里 down_proj 全零（不是贡献拆分后的 d）
                sd[p_add + "attn.o_proj.weight"] = torch.zeros_like(v2_sd[p_old + "attn.o_proj.weight"])
            new_idx += 1
    if verbose:
        print(f"build_v3_state_dict: {old_L}->{new_L} layers, ffn {old_h}->{new_h}, init_mode={init_mode}, "
              f"split_ratio={split_ratio}, sym_break={sym_break}, new_init_std={new_init_std}, insert_after={sorted(insert_after)}")
    return sd


def v3_config(name: str, base_cfg_dict: Optional[dict] = None) -> ModelConfig:
    from configs_v3 import CONFIGS_V3, EXPANSION
    kw = dict(CONFIGS_V3[name])
    cfg = ModelConfig(**kw)
    if base_cfg_dict:
        cfg.rope_theta = base_cfg_dict.get("rope_theta", cfg.rope_theta)
        cfg.rope_scale = base_cfg_dict.get("rope_scale", cfg.rope_scale)
        cfg.sliding_window = base_cfg_dict.get("sliding_window", cfg.sliding_window)
        cfg.max_seq_len = max(cfg.max_seq_len, base_cfg_dict.get("max_seq_len", 1024))
    return cfg


def param_report(cfg: ModelConfig) -> dict:
    m = TrinityLM(cfg)
    c = count_parameters(m)
    kv = cfg.n_layers * 2 * cfg.n_kv_heads * (cfg.d_model // cfg.n_heads) * 2
    return {"total": c["total"], "total_M": round(c["total"] / 1e6, 3),
            "kv_bytes_per_token": kv, "kv_kib_per_token": kv / 1024,
            "breakdown": c["breakdown"]}
