"""
MINIMO V2 — 从零手写的轻量级中文聊天语言模型（纯 PyTorch，无任何预训练权重）。
与 V1（modellab/ 的 Trinity-30M）完全独立：不同目录、不同 tokenizer、不同权重。

设计要点（全部自己实现，不加载、不蒸馏任何外部模型）：
  1. 解码器 Transformer：RMSNorm 预归一化 + 残差缩放初始化。
  2. RoPE 旋转位置编码，支持 rope_scale（NTK 式位置缩放）用于上下文外推。
  3. GQA 分组查询注意力 + QK-Norm（稳定小模型训练）。
  4. SwiGLU 前馈网络。
  5. 滑窗注意力（sliding window）+ 分块 prefill + 环形 KV Cache：
     训练时窗口内全注意力，推理时 KV Cache 只保留最近 W 个 token，
     显存不随对话长度增长 —— 这是迈向超长上下文（百万 token）的基础结构。
  6. 词嵌入与输出头权重共享（tied embeddings），省 500 万参数。

所有参数均随机初始化（normal 0, 0.02），从零开始反向传播训练。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIAL_TOKENS = [
    "<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>", "<system>",
]
NUM_SPECIAL = len(SPECIAL_TOKENS)          # 7
BYTE_BASE = NUM_SPECIAL                    # 7 .. 262  → 256 个字节回退 token
CHAR_BASE = BYTE_BASE + 256                # 263 起是语料里学到的汉字/字符


@dataclass
class ModelConfig:
    vocab_size: int = 12288
    d_model: int = 768
    n_layers: int = 14
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_hidden: int = 2048
    sliding_window: int = 0         # 0 表示全注意力（seq<=1024 全注意力即可）；长上下文时设窗口
    rope_theta: float = 10000.0     # 长上下文扩展时可调大（如 500000）或配 rope_scale
    rope_scale: float = 1.0         # >1 时把位置频率压缩，支持更长上下文外推
    dropout: float = 0.0
    tie_embeddings: bool = True
    max_seq_len: int = 1024         # 初期训练长度 1024；后续可评估 2048（rope_scale/theta 支持外推）
    attn_impl: str = "sdpa"         # 预留：后续可切换 flash/其它实现
    fast_causal: bool = False       # True 时无缓存全注意力用 SDPA is_causal=True，省显式掩码（需验证等价）

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 使用 PyTorch 融合 RMSNorm 算子（内部 fp32 累加），一次 kernel 完成
        w = self.weight
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)


def precompute_rope(dim: int, max_len: int, theta: float, scale: float,
                    device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 [T, D] 的 cos/sin 表（前半/后半重复），配合 rotate_half 一次乘加完成旋转。"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    inv_freq = inv_freq / scale
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)               # [T, dim/2]
    cos, sin = freqs.cos(), freqs.sin()
    return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]，cos/sin: [T, D]"""
    if cos.dtype != x.dtype:
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
    return x * cos[None, None, :, :] + rotate_half(x) * sin[None, None, :, :]


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.window = cfg.sliding_window if cfg.sliding_window and cfg.sliding_window > 0 else None

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,                       # [B, S, D]
        cos: torch.Tensor,                     # [S, hd/2]
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],     # [S, K] bool，True=可关注
        kv_cache: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        new_cache = None
        if kv_cache is not None:
            past_k, past_v = kv_cache
            if past_k is not None:
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)
            # 存储时只保留最近 W 个，显存有界；注意力计算用完整拼接结果
            if self.window is not None and k.shape[2] > self.window:
                new_cache = (k[:, :, -self.window:].contiguous(),
                             v[:, :, -self.window:].contiguous())
            else:
                new_cache = (k.contiguous(), v.contiguous())

        # GQA：KV 头数少于 Q 头数，交给 SDPA 的 enable_gqa 直接广播
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=self.n_heads != self.n_kv_heads)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=S > 1, enable_gqa=self.n_heads != self.n_kv_heads)

        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(out), new_cache


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = GQAAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(self, x, cos, sin, attn_mask, kv_cache=None):
        h, new_cache = self.attn(self.attn_norm(x), cos, sin, attn_mask, kv_cache)
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x, new_cache


class TrinityLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._rope_dev: Optional[torch.device] = None
        self._rope_len = 0
        self._rope_cos: Optional[torch.Tensor] = None
        self._rope_sin: Optional[torch.Tensor] = None
        self._rope_dtype: Optional[torch.dtype] = None
        self.apply(self._init_weights)
        self._residual_scale()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _residual_scale(self) -> None:
        # 残差分支输出投影按 1/sqrt(2L) 缩小，深一点的网络训练更稳
        std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=std)

    def rope(self, length: int, device: torch.device, dtype: torch.dtype):
        if ((self._rope_dev != device) or (length > self._rope_len)
                or (self._rope_cos is None) or (self._rope_dtype != dtype)):
            # 新缓存按需扩到 2 的幂次，避免长对话里反复重建
            max_len = 1024
            while max_len < length:
                max_len *= 2
            cos, sin = precompute_rope(
                self.cfg.d_model // self.cfg.n_heads, max_len,
                self.cfg.rope_theta, self.cfg.rope_scale, device)
            self._rope_cos = cos.to(dtype)
            self._rope_sin = sin.to(dtype)
            self._rope_len = max_len
            self._rope_dev = device
            self._rope_dtype = dtype
        return self._rope_cos, self._rope_sin

    def _build_mask(self, q_len: int, k_len: int, device: torch.device) -> torch.Tensor:
        qi = torch.arange(q_len, device=device)[:, None] + (k_len - q_len)
        ki = torch.arange(k_len, device=device)[None, :]
        mask = ki <= qi
        if self.cfg.sliding_window and self.cfg.sliding_window > 0:
            mask = mask & (ki > qi - self.cfg.sliding_window)
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,                       # [B, S]
        positions: Optional[torch.Tensor] = None,      # [S] 绝对位置（RoPE 用）
        kv_caches: Optional[List] = None,
        targets: Optional[torch.Tensor] = None,        # [B, S]
        pos_hint: Optional[int] = None,                # 最大绝对位置+1，避免 .item() 同步
        loss_only: bool = False,                       # 只对有效监督位置过 lm_head（SFT 省显存/算力）
        loss_normalizer: Optional[float] = None,       # loss_only 时 sum(CE)/normalizer
    ):
        B, S = input_ids.shape
        device = input_ids.device
        if positions is None:
            positions = torch.arange(S, device=device)
        need = max(pos_hint or 0, S)
        x = self.embed(input_ids)
        cos_all, sin_all = self.rope(need, device, x.dtype)
        cos, sin = cos_all[positions], sin_all[positions]

        caches_out = [] if kv_caches is not None else None
        past_len = 0
        if kv_caches is not None and kv_caches[0][0] is not None:
            past_len = kv_caches[0][0].shape[2]
        # 训练/首次 prefill 需要掩码；带上历史缓存的单步解码不需要（每层自注意力只看
        # 当前 1 个 query，无因果问题）
        attn_mask = None
        if getattr(self.cfg, "fast_causal", False) and kv_caches is None and not (self.cfg.sliding_window or 0):
            attn_mask = None  # SDPA 内部 is_causal=True 更快且等价（无缓存、无滑窗）
        elif kv_caches is None or S > 1:
            attn_mask = self._build_mask(S, past_len + S, device)

        if self.cfg.dropout > 0:
            x = F.dropout(x, p=self.cfg.dropout, training=self.training)
        use_ckpt = self.training and getattr(self, "grad_checkpointing", False) and kv_caches is None
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            if use_ckpt:
                x, new_cache = torch.utils.checkpoint.checkpoint(
                    block, x, cos, sin, attn_mask, cache, use_reentrant=False)
            else:
                x, new_cache = block(x, cos, sin, attn_mask, cache)
            if caches_out is not None:
                caches_out.append(new_cache)
        x = self.norm(x)
        if loss_only and targets is not None:
            B_, S_, D_ = x.shape
            flat = x.reshape(-1, D_)
            t = targets.reshape(-1)
            valid = t != -100
            n_valid = int(valid.sum().item())
            if n_valid > 0:
                sel_logits = self.lm_head(flat[valid])
                loss_sum = F.cross_entropy(sel_logits, t[valid], reduction="sum")
                denom = float(loss_normalizer) if loss_normalizer else float(n_valid)
                loss = loss_sum / max(1.0, denom)
            else:
                loss = flat.sum() * 0.0
            logits = None
            if caches_out is not None:
                return logits, loss, caches_out
            return logits, loss
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1),
                ignore_index=-100)
        if caches_out is not None:
            return logits, loss, caches_out
        return logits, loss

    # ---------------- 生成（手写采样 + KV Cache + 分块 prefill） ----------------
    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 256,
        temperature: float = 0.9,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.15,
        eos_id: int = 3,
        stop_texts: Tuple[str, ...] = (),
        tokenizer=None,
        on_token=None,
    ) -> Tuple[List[int], dict]:
        device = next(self.parameters()).device
        was_training = self.training
        self.eval()

        caches = [(None, None)] * self.cfg.n_layers
        pos = 0
        chunk = max(1, (self.cfg.sliding_window or 512))
        # 分块 prefill：即使喂几十万 token 的提示词，单块计算量也有界
        logits = None
        ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)
        for start in range(0, ids.shape[1], chunk):
            part = ids[:, start:start + chunk]
            positions = torch.arange(pos, pos + part.shape[1], device=device)
            logits, _, caches = self.forward(part, positions=positions, kv_caches=caches,
                                             pos_hint=pos + part.shape[1])
            pos += part.shape[1]

        generated: List[int] = []
        text = ""
        counts = {}
        for _ in range(max_new_tokens):
            next_logits = logits[0, -1, :].float()
            if temperature <= 0:
                # 修复：贪心解码同样应用 repetition_penalty（旧版只在 temperature>0 分支执行）
                if repetition_penalty and repetition_penalty != 1.0 and generated:
                    uniq = torch.tensor(sorted(set(generated)), device=device, dtype=torch.long)
                    vals = next_logits[uniq]
                    next_logits[uniq] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty)
                nxt = int(torch.argmax(next_logits).item())
            else:
                next_logits = next_logits / temperature
                if repetition_penalty and repetition_penalty != 1.0 and generated:
                    uniq = torch.tensor(sorted(set(generated)), device=device, dtype=torch.long)
                    vals = next_logits[uniq]
                    next_logits[uniq] = torch.where(
                        vals > 0, vals / repetition_penalty, vals * repetition_penalty)
                if top_k and top_k > 0:
                    k = min(top_k, next_logits.numel())
                    kth = torch.topk(next_logits, k).values[-1]
                    next_logits = next_logits.masked_fill(next_logits < kth, float("-inf"))
                probs = F.softmax(next_logits, dim=-1)
                if top_p and top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    cut = cumulative > top_p
                    cut[1:] = cut[:-1].clone()
                    cut[0] = False
                    sorted_probs[cut] = 0.0
                    probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)
                    probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1).item())
            counts[nxt] = counts.get(nxt, 0) + 1
            generated.append(nxt)
            if nxt == eos_id:
                break
            if tokenizer is not None:
                piece = tokenizer.decode([nxt])
                text += piece
                if on_token is not None:
                    on_token(piece, text)
                if stop_texts and any(stop in text for stop in stop_texts):
                    break
            tok = torch.tensor([[nxt]], device=device, dtype=torch.long)
            positions = torch.tensor([pos], device=device)
            logits, _, caches = self.forward(tok, positions=positions, kv_caches=caches,
                                             pos_hint=pos + 1)
            pos += 1

        if was_training:
            self.train()
        return generated, {"prompt_tokens": len(prompt_ids), "generated_tokens": len(generated)}


# ---------------- 参数统计 / 架构报告 ----------------
def count_parameters(model: nn.Module) -> dict:
    breakdown: dict = {}
    total = 0
    seen = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        total += n
        top = name.split(".")[0]
        breakdown[top] = breakdown.get(top, 0) + n
    return {"total": total, "breakdown": breakdown}


def architecture_report(cfg: ModelConfig) -> dict:
    head_dim = cfg.d_model // cfg.n_heads
    per_block = {
        "attn.q_proj": cfg.d_model * cfg.n_heads * head_dim,
        "attn.k_proj": cfg.d_model * cfg.n_kv_heads * head_dim,
        "attn.v_proj": cfg.d_model * cfg.n_kv_heads * head_dim,
        "attn.o_proj": cfg.n_heads * head_dim * cfg.d_model,
        "mlp.gate_proj": cfg.d_model * cfg.ffn_hidden,
        "mlp.up_proj": cfg.d_model * cfg.ffn_hidden,
        "mlp.down_proj": cfg.ffn_hidden * cfg.d_model,
        "norms": 4 * head_dim + 4 * cfg.d_model,
    }
    per_block_total = sum(per_block.values())
    embed = cfg.vocab_size * cfg.d_model
    lm_head = 0 if cfg.tie_embeddings else cfg.vocab_size * cfg.d_model
    total = embed + per_block_total * cfg.n_layers + lm_head + cfg.d_model
    kv_per_token = cfg.n_layers * 2 * cfg.n_kv_heads * head_dim * 2  # bf16 bytes
    return {
        "name": "MINIMO V2",
        "config": cfg.to_dict(),
        "total_params": total,
        "total_params_human": f"{total/1e6:.2f}M",
        "per_block": per_block,
        "per_block_total": per_block_total,
        "embedding": embed,
        "lm_head": lm_head,
        "tied_embeddings": cfg.tie_embeddings,
        "kv_cache_bytes_per_token": kv_per_token,
        "kv_cache_with_window_bytes": kv_per_token * (cfg.sliding_window or 0),
        "notes": [
            "RMSNorm 预归一化 + SwiGLU 前馈 + GQA(8Q/2KV) + QK-Norm",
            "RoPE 旋转位置编码，rope_scale 可做 NTK 式上下文外推",
            "滑窗注意力 + 环形 KV Cache：长对话显存恒定（O(W) 每层）",
            "分块 prefill：长提示词按窗口大小分块前向，单块计算量有界",
            "Long-term 1M 上下文：滑窗结构已就绪，后续可叠加记忆压缩/递归状态",
        ],
    }


DEFAULT_CONFIG = ModelConfig()


if __name__ == "__main__":
    import json
    report = architecture_report(DEFAULT_CONFIG)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    m = TrinityLM(DEFAULT_CONFIG)
    print("actual params:", count_parameters(m)["total"])
