"""Causal row-wise Triton softmax."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def causal_softmax_kernel(x_ptr, y_ptr, n_cols: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row_id = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    col_mask = offsets < n_cols
    causal_mask = offsets <= row_id
    mask = col_mask & causal_mask
    row_start = row_id * n_cols
    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    y = num / den
    tl.store(y_ptr + row_start + offsets, y, mask=col_mask)


def causal_softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.dim() == 2 and x.is_contiguous()
    rows, cols = x.shape
    assert rows == cols, "causal demo expects square [T,T] scores"
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(cols)
    causal_softmax_kernel[(rows,)](x, y, cols, BLOCK_SIZE=block_size)
    return y


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    torch.manual_seed(0)
    T = 512
    x = torch.randn(T, T, device="cuda")
    y = causal_softmax_triton(x)
    mask = torch.triu(torch.ones(T, T, device="cuda", dtype=torch.bool), diagonal=1)
    ref = torch.softmax(x.masked_fill(mask, -float("inf")), dim=-1)
    print("max error:", (y - ref).abs().max().item())
    print("future max:", y.masked_select(mask).abs().max().item())
    print("correct?", torch.allclose(y, ref, atol=1e-6, rtol=1e-6))
