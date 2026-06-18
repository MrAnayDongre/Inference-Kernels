from __future__ import annotations

import argparse
import torch
import triton
import triton.language as tl


@torch.no_grad()
def quantize_weight_per_channel_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-output-channel int8 weight-only quantization.

    weight: [K, N] fp16/fp32
    returns:
      weight_q: [K, N] int8
      scales:   [N] fp32
    """
    weight_fp32 = weight.float()
    scales = weight_fp32.abs().amax(dim=0) / 127.0
    scales = torch.clamp(scales, min=1e-8)

    weight_q = torch.round(weight_fp32 / scales).clamp(-127, 127).to(torch.int8)
    return weight_q.contiguous(), scales.contiguous()


@torch.no_grad()
def quant_linear_reference(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """
    PyTorch reference that materializes dequantized weights.

    This is the simple baseline:
      W_deq = W_int8 * scales
      y = x @ W_deq
    """
    weight_deq = weight_q.float() * scales
    return x.float() @ weight_deq


@triton.jit
def _quant_linear_int8_simt_kernel(
    x_ptr,
    weight_q_ptr,
    scales_ptr,
    out_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    SM120-safe fallback kernel.

    This intentionally avoids tl.dot because some Triton versions fail while
    lowering tl.dot on RTX 50-series / compute capability 12.0.

    One program computes a [BLOCK_M, BLOCK_N] output tile.
    It loops over K and accumulates:
      out[m, n] += x[m, k] * (weight_q[k, n] * scale[n])
    """

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    scales = tl.load(
        scales_ptr + offs_n,
        mask=offs_n < N,
        other=0.0,
    )

    for k0 in range(0, K, BLOCK_K):
        for kk in tl.static_range(0, BLOCK_K):
            k_idx = k0 + kk

            x_vals = tl.load(
                x_ptr + offs_m * K + k_idx,
                mask=(offs_m < M) & (k_idx < K),
                other=0.0,
            ).to(tl.float32)

            w_q_vals = tl.load(
                weight_q_ptr + k_idx * N + offs_n,
                mask=(k_idx < K) & (offs_n < N),
                other=0,
            ).to(tl.float32)

            w_vals = w_q_vals * scales

            acc += x_vals[:, None] * w_vals[None, :]

    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@torch.no_grad()
def quant_linear_triton(
    x: torch.Tensor,
    weight_q: torch.Tensor,
    scales: torch.Tensor,
    block_m: int = 8,
    block_n: int = 32,
    block_k: int = 32,
) -> torch.Tensor:
    """
    Fused int8 dequant + matmul.

    x:         [M, K] fp16 CUDA tensor
    weight_q: [K, N] int8 CUDA tensor
    scales:   [N] fp32 CUDA tensor
    returns:  [M, N] fp32 CUDA tensor

    This version does not use tl.dot, so it is safer on RTX 50-series GPUs
    where Triton tl.dot lowering may fail.
    """
    assert x.is_cuda and weight_q.is_cuda and scales.is_cuda
    assert x.dtype == torch.float16
    assert weight_q.dtype == torch.int8
    assert scales.dtype == torch.float32
    assert x.ndim == 2 and weight_q.ndim == 2 and scales.ndim == 1

    M, K = x.shape
    K_w, N = weight_q.shape

    assert K == K_w
    assert scales.shape[0] == N

    x = x.contiguous()
    weight_q = weight_q.contiguous()
    scales = scales.contiguous()

    out = torch.empty((M, N), device=x.device, dtype=torch.float32)

    grid = (
        triton.cdiv(M, block_m),
        triton.cdiv(N, block_n),
    )

    _quant_linear_int8_simt_kernel[grid](
        x,
        weight_q,
        scales,
        out,
        M,
        K,
        N,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )

    return out


def benchmark(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        fn()
    end.record()

    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def print_environment() -> None:
    print("=" * 80)
    print("Environment")
    print("=" * 80)
    print(f"torch:  {torch.__version__}")
    print(f"triton: {triton.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"torch cuda: {torch.version.cuda}")
        print(f"gpu: {torch.cuda.get_device_name(0)}")
        print(f"compute capability: {torch.cuda.get_device_capability(0)}")


def run_case(
    M: int,
    K: int,
    N: int,
    block_m: int,
    block_n: int,
    block_k: int,
    iters: int,
) -> None:
    torch.manual_seed(0)
    device = "cuda"

    x = torch.randn((M, K), device=device, dtype=torch.float16)
    weight = torch.randn((K, N), device=device, dtype=torch.float16) * 0.02

    weight_q, scales = quantize_weight_per_channel_int8(weight)

    y_ref = quant_linear_reference(x, weight_q, scales)
    y_tri = quant_linear_triton(
        x,
        weight_q,
        scales,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )

    abs_err = (y_ref - y_tri).abs()
    max_err = abs_err.max().item()
    mean_err = abs_err.mean().item()
    rel_err = (abs_err / y_ref.abs().clamp_min(1e-6)).mean().item()

    weight_fp16_mb = weight.numel() * 2 / 1024**2
    weight_int8_mb = (weight_q.numel() + scales.numel() * 4) / 1024**2
    memory_reduction = weight_fp16_mb / weight_int8_mb

    weight_deq_fp16 = (weight_q.float() * scales).half()

    torch_predeq_ms = benchmark(lambda: x @ weight_deq_fp16, iters=iters)
    torch_deq_ms = benchmark(lambda: quant_linear_reference(x, weight_q, scales), iters=iters)
    triton_ms = benchmark(
        lambda: quant_linear_triton(
            x,
            weight_q,
            scales,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
        ),
        iters=iters,
    )

    print_environment()

    print("=" * 80)
    print("INT8 weight-only linear: fused Triton dequant + matmul")
    print("=" * 80)
    print(f"Shape: x=[{M}, {K}], W=[{K}, {N}]")
    print(f"Blocks: BLOCK_M={block_m}, BLOCK_N={block_n}, BLOCK_K={block_k}")
    print()
    print("Correctness vs PyTorch dequant reference")
    print(f"max_err:  {max_err:.6f}")
    print(f"mean_err: {mean_err:.6f}")
    print(f"rel_err:  {rel_err:.6f}")
    print()
    print("Weight memory")
    print(f"FP16 weight:       {weight_fp16_mb:.2f} MB")
    print(f"INT8 + scales:     {weight_int8_mb:.2f} MB")
    print(f"Memory reduction:  {memory_reduction:.2f}x")
    print()
    print("Timing")
    print(f"PyTorch pre-dequantized fp16 matmul: {torch_predeq_ms:.4f} ms")
    print(f"PyTorch dequant + matmul:            {torch_deq_ms:.4f} ms")
    print(f"Triton SIMT fused dequant + matmul:  {triton_ms:.4f} ms")
    print()
    print("Speed ratios")
    print(f"Triton vs PyTorch dequant+matmul: {torch_deq_ms / triton_ms:.2f}x")
    print(f"Triton vs pre-dequantized GEMM:   {torch_predeq_ms / triton_ms:.2f}x")
    print()
    print("Note")
    print("This fallback avoids tl.dot for RTX 50-series compatibility.")
    print("It is expected to be slower than cuBLAS-backed PyTorch matmul.")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--K", type=int, default=512)
    parser.add_argument("--N", type=int, default=1024)
    parser.add_argument("--block-m", type=int, default=8)
    parser.add_argument("--block-n", type=int, default=32)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this Triton benchmark.")

    run_case(
        M=args.M,
        K=args.K,
        N=args.N,
        block_m=args.block_m,
        block_n=args.block_n,
        block_k=args.block_k,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()