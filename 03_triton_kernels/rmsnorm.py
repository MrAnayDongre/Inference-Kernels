"""Fused Triton RMSNorm."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(x_ptr, weight_ptr, y_ptr, n_cols: tl.constexpr, eps: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_id = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_id * n_cols

    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    mean_square = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(mean_square + eps)
    y = x * rstd * w
    tl.store(y_ptr + row_start + offsets, y, mask=mask)


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert x.is_cuda and weight.is_cuda
    assert x.dim() == 2 and weight.dim() == 1
    assert x.shape[1] == weight.shape[0]
    assert x.is_contiguous() and weight.is_contiguous()
    rows, cols = x.shape
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(cols)
    rmsnorm_kernel[(rows,)](x, weight, y, cols, eps, BLOCK_SIZE=block_size)
    return y


def rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean_square = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_square + eps) * weight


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
    x = torch.randn(4096, 4096, device="cuda")
    w = torch.randn(4096, device="cuda")
    y = rmsnorm_triton(x, w)
    ref = rmsnorm_torch(x, w)
    print("max error:", (y - ref).abs().max().item())
    print("correct?", torch.allclose(y, ref, atol=1e-5, rtol=1e-5))
    torch_ms = benchmark_ms(lambda: rmsnorm_torch(x, w))
    triton_ms = benchmark_ms(lambda: rmsnorm_triton(x, w))
    bytes_moved = 3 * x.numel() * x.element_size()
    print(f"PyTorch time: {torch_ms:.4f} ms")
    print(f"Triton time:  {triton_ms:.4f} ms")
    print(f"speedup:      {torch_ms / triton_ms:.2f}x")
    print(f"Triton BW:    {bytes_moved / (triton_ms / 1000) / 1e9:.2f} GB/s")
