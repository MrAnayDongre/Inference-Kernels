"""Fused SwiGLU activation in Triton.

This intentionally fuses only the activation part:
    out = silu(gate) * up
GEMMs that produce gate/up should stay in cuBLAS/cuBLASLt.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    out = gate * tl.sigmoid(gate) * up
    tl.store(out_ptr + offsets, out, mask=mask)


def swiglu_triton(gate: torch.Tensor, up: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    assert gate.is_cuda and up.is_cuda
    assert gate.shape == up.shape
    assert gate.is_contiguous() and up.is_contiguous()
    out = torch.empty_like(gate)
    grid = (triton.cdiv(gate.numel(), block_size),)
    swiglu_kernel[grid](gate, up, out, gate.numel(), BLOCK_SIZE=block_size)
    return out


def swiglu_torch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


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
    gate = torch.randn(4096, 11008, device="cuda")
    up = torch.randn_like(gate)
    y = swiglu_triton(gate, up)
    ref = swiglu_torch(gate, up)
    print("max error:", (y - ref).abs().max().item())
    print("correct?", torch.allclose(y, ref, atol=1e-5, rtol=1e-5))
    torch_ms = benchmark_ms(lambda: swiglu_torch(gate, up))
    triton_ms = benchmark_ms(lambda: swiglu_triton(gate, up))
    print(f"PyTorch time: {torch_ms:.4f} ms")
    print(f"Triton time:  {triton_ms:.4f} ms")
    print(f"speedup:      {torch_ms / triton_ms:.2f}x")
