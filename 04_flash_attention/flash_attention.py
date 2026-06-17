"""Learning-grade FlashAttention-style forward pass in Triton.

This implements tiled QK, causal masking, online softmax, and streaming
accumulation of P @ V without materializing the full [T,T] score/probability
matrices.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def flash_attention_forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    T: tl.constexpr,
    D: tl.constexpr,
    sm_scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    base = pid_bh * T * D

    q_ptrs = q_ptr + base + offs_m[:, None] * D + offs_d[None, :]
    q_mask = (offs_m[:, None] < T) & (offs_d[None, :] < D)
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, T, BLOCK_N):
        n_idxs = start_n + offs_n

        k_ptrs = k_ptr + base + n_idxs[:, None] * D + offs_d[None, :]
        kv_mask = (n_idxs[:, None] < T) & (offs_d[None, :] < D)
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)

        v_ptrs = v_ptr + base + n_idxs[:, None] * D + offs_d[None, :]
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

        scores = tl.dot(q, tl.trans(k), input_precision="tf32") * sm_scale
        scores = tl.where(n_idxs[None, :] < T, scores, -float("inf"))

        if CAUSAL:
            causal_mask = n_idxs[None, :] <= offs_m[:, None]
            scores = tl.where(causal_mask, scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_new = l_i * alpha + tl.sum(p, axis=1)

        # p is fp32 because scores are fp32. Cast V to fp32 so tl.dot operands match
        # for fp16 inputs as well.
        v_fp32 = v.to(tl.float32)
        acc = acc * alpha[:, None] + tl.dot(p, v_fp32, input_precision="tf32")

        m_i = m_new
        l_i = l_new

    out = acc / l_i[:, None]
    out_ptrs = out_ptr + base + offs_m[:, None] * D + offs_d[None, :]
    out_mask = (offs_m[:, None] < T) & (offs_d[None, :] < D)
    tl.store(out_ptrs, out, mask=out_mask)


def flash_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    block_m: int = 16,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    assert q.is_cuda and k.is_cuda and v.is_cuda, "q/k/v must be CUDA tensors"
    assert q.shape == k.shape == v.shape, "q/k/v must have same shape"
    assert q.dim() == 4, "q/k/v must be [B,H,T,D]"
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()

    B, H, T, D = q.shape
    assert D <= 128, "learning kernel supports D <= 128"
    assert block_m in [16, 32, 64]
    assert block_n in [32, 64, 128]

    q_flat = q.reshape(B * H, T, D)
    k_flat = k.reshape(B * H, T, D)
    v_flat = v.reshape(B * H, T, D)
    out = torch.empty_like(q_flat)

    block_d = triton.next_power_of_2(D)
    sm_scale = 1.0 / math.sqrt(D)
    grid = (triton.cdiv(T, block_m), B * H)

    flash_attention_forward_kernel[grid](
        q_flat,
        k_flat,
        v_flat,
        out,
        T,
        D,
        sm_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        CAUSAL=causal,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out.reshape(B, H, T, D)


def attention_torch_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True) -> torch.Tensor:
    B, H, T, D = q.shape
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
    if causal:
        mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask[None, None, :, :], -float("inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


def benchmark_ms(fn, warmup: int = 10, repeat: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeat


def benchmark_flash_attention(B=1, H=8, T=512, D=64, causal=True, block_m=16, block_n=64, dtype=torch.float32, repeat=50):
    torch.manual_seed(0)
    q = torch.randn(B, H, T, D, device="cuda", dtype=dtype).contiguous()
    k = torch.randn(B, H, T, D, device="cuda", dtype=dtype).contiguous()
    v = torch.randn(B, H, T, D, device="cuda", dtype=dtype).contiguous()

    out_triton = flash_attention_triton(q, k, v, causal=causal, block_m=block_m, block_n=block_n)
    out_torch = attention_torch_reference(q, k, v, causal=causal)
    max_error = (out_triton.float() - out_torch.float()).abs().max().item()
    atol, rtol = (1e-2, 1e-2) if dtype == torch.float32 else (5e-2, 5e-2)
    correct = torch.allclose(out_triton, out_torch, atol=atol, rtol=rtol)

    torch_ms = benchmark_ms(lambda: attention_torch_reference(q, k, v, causal=causal), repeat=repeat)
    triton_ms = benchmark_ms(lambda: flash_attention_triton(q, k, v, causal=causal, block_m=block_m, block_n=block_n), repeat=repeat)

    element_size = torch.empty((), dtype=dtype, device="cuda").element_size()
    score_matrix_mb = B * H * T * T * element_size / 1024 / 1024

    print("=" * 80)
    print(f"Shape: B={B}, H={H}, T={T}, D={D}, causal={causal}, dtype={dtype}")
    print(f"Blocks: BLOCK_M={block_m}, BLOCK_N={block_n}")
    print(f"Correct? {correct}")
    print(f"Max error: {max_error:.6e}")
    print(f"PyTorch attention time:   {torch_ms:.4f} ms")
    print(f"Triton flash-style time: {triton_ms:.4f} ms")
    print(f"Speedup:                 {torch_ms / triton_ms:.2f}x")
    print(f"Score matrix avoided:    {score_matrix_mb:.2f} MB")
    print("=" * 80)

    return {
        "correct": correct,
        "max_error": max_error,
        "torch_ms": torch_ms,
        "triton_ms": triton_ms,
        "speedup": torch_ms / triton_ms,
        "score_matrix_mb": score_matrix_mb,
        "block_m": block_m,
        "block_n": block_n,
    }


def test_flash_attention_correctness() -> bool:
    test_cases = [
        (2, 4, 128, 64, True, 16, 64, torch.float32),
        (2, 4, 128, 64, False, 16, 64, torch.float32),
        (1, 8, 256, 64, True, 16, 64, torch.float32),
        (1, 8, 256, 64, False, 16, 64, torch.float32),
        (1, 4, 128, 80, True, 16, 32, torch.float32),
        (1, 4, 128, 64, True, 16, 64, torch.float16),
        (1, 4, 128, 64, False, 16, 64, torch.float16),
    ]
    all_ok = True
    print("=" * 80)
    print("FLASHATTENTION-STYLE CORRECTNESS TESTS")
    print("=" * 80)
    for B, H, T, D, causal, block_m, block_n, dtype in test_cases:
        q = torch.randn(B, H, T, D, device="cuda", dtype=dtype).contiguous()
        k = torch.randn(B, H, T, D, device="cuda", dtype=dtype).contiguous()
        v = torch.randn(B, H, T, D, device="cuda", dtype=dtype).contiguous()
        out_triton = flash_attention_triton(q, k, v, causal=causal, block_m=block_m, block_n=block_n)
        out_torch = attention_torch_reference(q, k, v, causal=causal)
        max_error = (out_triton.float() - out_torch.float()).abs().max().item()
        atol, rtol = (1e-2, 1e-2) if dtype == torch.float32 else (5e-2, 5e-2)
        correct = torch.allclose(out_triton, out_torch, atol=atol, rtol=rtol)
        all_ok = all_ok and bool(correct)
        print(f"B={B}, H={H}, T={T}, D={D}, causal={causal}, dtype={dtype}, BM={block_m}, BN={block_n}")
        print(f"max error: {max_error:.6e} correct? {correct}")
    print("ALL CORRECT?", all_ok)
    return all_ok


def tune_t4_safe() -> list[dict]:
    configs = [(16, 32), (16, 64), (32, 32), (32, 64), (64, 32)]
    results = []
    for bm, bn in configs:
        try:
            results.append(benchmark_flash_attention(B=1, H=16, T=1024, D=64, causal=True, block_m=bm, block_n=bn, repeat=30))
        except Exception as exc:
            print(f"failed BM={bm} BN={bn}: {exc}")
    if results:
        best = min([r for r in results if r["correct"]], key=lambda r: r["triton_ms"])
        print("best:", best)
    return results


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    print("GPU:", torch.cuda.get_device_name(0))
    test_flash_attention_correctness()
    benchmark_flash_attention(B=1, H=8, T=256, D=64, causal=True, block_m=16, block_n=64, repeat=30)
    benchmark_flash_attention(B=1, H=8, T=512, D=64, causal=True, block_m=16, block_n=64, repeat=30)
    benchmark_flash_attention(B=1, H=8, T=1024, D=64, causal=True, block_m=16, block_n=64, repeat=30)
    benchmark_flash_attention(B=1, H=16, T=1024, D=64, causal=True, block_m=16, block_n=64, repeat=30)
    benchmark_flash_attention(B=1, H=8, T=512, D=64, causal=False, block_m=16, block_n=64, repeat=30)
    tune_t4_safe()
    benchmark_flash_attention(B=1, H=16, T=1024, D=64, causal=True, block_m=32, block_n=64, dtype=torch.float16, repeat=30)
