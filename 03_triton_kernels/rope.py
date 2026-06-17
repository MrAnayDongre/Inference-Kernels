"""Triton RoPE kernel.

Applies rotary position embedding to one token-head row per Triton program.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def rope_kernel(x_ptr, cos_ptr, sin_ptr, out_ptr, num_heads: tl.constexpr, head_dim: tl.constexpr, num_pairs: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_id = tl.program_id(0)
    token_id = row_id // num_heads
    pair_offsets = tl.arange(0, BLOCK_SIZE)
    mask = pair_offsets < num_pairs
    row_start = row_id * head_dim

    even_offsets = 2 * pair_offsets
    odd_offsets = 2 * pair_offsets + 1

    x_even = tl.load(x_ptr + row_start + even_offsets, mask=mask, other=0.0).to(tl.float32)
    x_odd = tl.load(x_ptr + row_start + odd_offsets, mask=mask, other=0.0).to(tl.float32)
    cos = tl.load(cos_ptr + token_id * num_pairs + pair_offsets, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + token_id * num_pairs + pair_offsets, mask=mask, other=0.0).to(tl.float32)

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    tl.store(out_ptr + row_start + even_offsets, out_even, mask=mask)
    tl.store(out_ptr + row_start + odd_offsets, out_odd, mask=mask)


def build_rope_cache(num_tokens: int, head_dim: int, device: str, dtype=torch.float32, base: float = 10000.0):
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(num_tokens, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs).to(dtype).contiguous(), torch.sin(freqs).to(dtype).contiguous()


def rope_triton(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and cos.is_cuda and sin.is_cuda
    assert x.dim() == 3 and cos.dim() == 2 and sin.dim() == 2
    assert x.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()
    num_tokens, num_heads, head_dim = x.shape
    assert head_dim % 2 == 0
    assert cos.shape == (num_tokens, head_dim // 2)
    assert sin.shape == (num_tokens, head_dim // 2)
    out = torch.empty_like(x)
    num_pairs = head_dim // 2
    block_size = triton.next_power_of_2(num_pairs)
    rope_kernel[(num_tokens * num_heads,)](x, cos, sin, out, num_heads, head_dim, num_pairs, BLOCK_SIZE=block_size)
    return out


def rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2].float()
    x_odd = x[..., 1::2].float()
    cos = cos[:, None, :].float()
    sin = sin[:, None, :].float()
    out = torch.empty_like(x)
    out[..., 0::2] = (x_even * cos - x_odd * sin).to(x.dtype)
    out[..., 1::2] = (x_even * sin + x_odd * cos).to(x.dtype)
    return out


def benchmark_ms(fn, warmup: int = 25, repeat: int = 100) -> float:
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


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    torch.manual_seed(0)
    x = torch.randn(4096, 32, 128, device="cuda")
    cos, sin = build_rope_cache(4096, 128, device="cuda")
    y = rope_triton(x, cos, sin)
    ref = rope_torch(x, cos, sin)
    print("max error:", (y - ref).abs().max().item())
    print("correct?", torch.allclose(y, ref, atol=1e-5, rtol=1e-5))
    torch_ms = benchmark_ms(lambda: rope_torch(x, cos, sin))
    triton_ms = benchmark_ms(lambda: rope_triton(x, cos, sin))
    print(f"PyTorch time: {torch_ms:.4f} ms")
    print(f"Triton time:  {triton_ms:.4f} ms")
    print(f"speedup:      {torch_ms / triton_ms:.2f}x")
