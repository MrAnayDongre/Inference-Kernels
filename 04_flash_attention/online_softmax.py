"""Online softmax and online attention reference implementations."""

from __future__ import annotations

import math

import torch


def online_softmax_stats(x: torch.Tensor, block_size: int):
    m = torch.tensor(-float("inf"), device=x.device, dtype=x.dtype)
    l = torch.tensor(0.0, device=x.device, dtype=x.dtype)
    for start in range(0, x.numel(), block_size):
        block = x[start : start + block_size]
        block_m = block.max()
        m_new = torch.maximum(m, block_m)
        l = l * torch.exp(m - m_new) + torch.exp(block - m_new).sum()
        m = m_new
    return m, l


def online_attention_one_query(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_size: int):
    d = q.shape[0]
    m = torch.tensor(-float("inf"), device=q.device, dtype=torch.float32)
    l = torch.tensor(0.0, device=q.device, dtype=torch.float32)
    acc = torch.zeros(d, device=q.device, dtype=torch.float32)
    qf = q.float()
    for start in range(0, k.shape[0], block_size):
        kb = k[start : start + block_size].float()
        vb = v[start : start + block_size].float()
        scores = (kb @ qf) / math.sqrt(d)
        block_m = scores.max()
        m_new = torch.maximum(m, block_m)
        alpha = torch.exp(m - m_new)
        p = torch.exp(scores - m_new)
        l = l * alpha + p.sum()
        acc = acc * alpha + p @ vb
        m = m_new
    return acc / l


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    x = torch.randn(25, device=device) * 5
    m_ref = x.max()
    l_ref = torch.exp(x - m_ref).sum()
    m, l = online_softmax_stats(x, block_size=4)
    print("max close?", torch.allclose(m, m_ref))
    print("denom close?", torch.allclose(l, l_ref, atol=1e-6, rtol=1e-6))

    q = torch.randn(64, device=device)
    k = torch.randn(128, 64, device=device)
    v = torch.randn(128, 64, device=device)
    out = online_attention_one_query(q, k, v, block_size=16)
    scores = (k @ q) / math.sqrt(64)
    ref = torch.softmax(scores, dim=0) @ v
    print("attention close?", torch.allclose(out, ref, atol=1e-5, rtol=1e-5))
