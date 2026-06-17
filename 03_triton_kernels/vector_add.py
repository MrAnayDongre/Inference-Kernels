"""Triton vector add: the first kernel.

One Triton program owns a contiguous block of elements.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(a_ptr, b_ptr, c_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0)
    tl.store(c_ptr + offsets, a + b, mask=mask)


def vector_add_triton(a: torch.Tensor, b: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    assert a.is_cuda and b.is_cuda
    assert a.shape == b.shape
    assert a.is_contiguous() and b.is_contiguous()
    c = torch.empty_like(a)
    grid = (triton.cdiv(a.numel(), block_size),)
    vector_add_kernel[grid](a, b, c, a.numel(), BLOCK_SIZE=block_size)
    return c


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
    n = 16_000_000
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    c = vector_add_triton(a, b)
    ref = a + b
    print("correct?", torch.allclose(c, ref))
    torch_ms = benchmark_ms(lambda: a + b)
    triton_ms = benchmark_ms(lambda: vector_add_triton(a, b))
    bytes_moved = 3 * n * a.element_size()
    print(f"PyTorch time: {torch_ms:.4f} ms")
    print(f"Triton time:  {triton_ms:.4f} ms")
    print(f"speedup:      {torch_ms / triton_ms:.2f}x")
    print(f"Triton BW:    {bytes_moved / (triton_ms / 1000) / 1e9:.2f} GB/s")
