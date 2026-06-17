"""Tiny GPT with KV cache support.

This file is intentionally small and explicit. It demonstrates:
- [B, T, C] token representation
- [B, H, T, D] attention layout
- causal attention
- per-layer KV cache
- prefill vs decode mechanics
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KVCache = Tuple[torch.Tensor, torch.Tensor]


@dataclass
class TinyGPTConfig:
    vocab_size: int = 256
    block_size: int = 128
    n_layers: int = 3
    n_heads: int = 4
    n_embd: int = 128
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_heads == 0
        return self.n_embd // self.n_heads


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.config = config
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.out = nn.Linear(config.n_embd, config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
        causal: bool = True,
    ) -> Tuple[torch.Tensor, Optional[KVCache], torch.Tensor]:
        B, T, C = x.shape
        H = self.config.n_heads
        D = self.config.head_dim

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k_all = torch.cat([past_k, k], dim=2)
            v_all = torch.cat([past_v, v], dim=2)
        else:
            k_all = k
            v_all = v

        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(D)

        if causal and past_kv is None:
            S = k_all.shape[2]
            mask = torch.triu(torch.ones(T, S, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask[None, None, :, :], -float("inf"))

        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v_all)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.out(y)

        present_kv = (k_all, v_all) if use_cache else None
        return y, present_kv, attn


class MLP(nn.Module):
    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache], torch.Tensor]:
        attn_out, present_kv, attn = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, present_kv, attn


class TinyGPT(nn.Module):
    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ):
        B, T = idx.shape
        assert T <= self.config.block_size

        if past_kvs is None:
            past_len = 0
            past_kvs = [None] * len(self.blocks)  # type: ignore[list-item]
        else:
            past_len = past_kvs[0][0].shape[2]

        positions = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)[None, :, :]

        presents = []
        attn_maps = []
        for block, past_kv in zip(self.blocks, past_kvs):
            x, present, attn = block(x, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                presents.append(present)
            attn_maps.append(attn)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(B * T, -1), targets.reshape(B * T))

        return logits, loss, (presents if use_cache else None), attn_maps


@torch.no_grad()
def generate_naive(model: TinyGPT, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size :]
        logits, _, _, _ = model(idx_cond, use_cache=False)
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
    return idx


@torch.no_grad()
def generate_cached(model: TinyGPT, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    model.eval()
    logits, _, past_kvs, _ = model(idx, use_cache=True)
    next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    idx = torch.cat([idx, next_id], dim=1)

    for _ in range(max_new_tokens - 1):
        logits, _, past_kvs, _ = model(next_id, past_kvs=past_kvs, use_cache=True)
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)

    return idx


if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TinyGPTConfig(vocab_size=50, block_size=64, n_layers=3, n_heads=2, n_embd=8)
    model = TinyGPT(cfg).to(device)
    idx = torch.randint(0, cfg.vocab_size, (2, 4), device=device)

    logits, loss, past_kvs, attn_maps = model(idx, use_cache=True)
    print("logits", tuple(logits.shape))
    print("num layer caches", len(past_kvs))
    print("layer 0 K", tuple(past_kvs[0][0].shape))

    out_naive = generate_naive(model, idx, max_new_tokens=8)
    out_cached = generate_cached(model, idx, max_new_tokens=8)
    print("outputs equal?", torch.equal(out_naive, out_cached))
