# Inference Kernels from Scratch

A hands-on LLM inference systems repo built from first principles: KV cache, paged KV allocation, Triton kernels, FlashAttention-style tiled attention, and PagedAttention-style decode.

This repo is intentionally educational. The goal is not to replace production kernels from FlashAttention, vLLM, PyTorch SDPA, or vendor libraries. The goal is to make the core mechanisms visible, runnable, benchmarkable, and explainable.

Built by **Anay Dongre** while studying LLM inference systems, GPU kernels, and serving internals.

---

## Why this repo exists

Modern LLM inference speed is controlled by a few recurring ideas:

- **KV cache** turns decode from recomputing the entire prompt into appending one K/V token per layer.
- **Kernel fusion** removes avoidable global-memory traffic for memory-bound operations like RMSNorm, RoPE, SwiGLU activation, and masked softmax.
- **FlashAttention** avoids materializing the full `[T, T]` attention score/probability matrices by streaming K/V tiles and using online softmax.
- **PagedAttention** avoids requiring contiguous KV cache allocation by reading K/V through block-table indirection.
- **GEMM is different**: matmul is usually best delegated to cuBLAS/cuBLASLt because vendor kernels exploit tensor cores, deep tiling, pipelining, and algorithm selection.

This repo implements each of those ideas directly.

---

## What is included

| Area | File(s) | What it demonstrates |
|---|---|---|
| KV cache | `01_kv_cache/` | TinyGPT, prefill vs decode, cached generation, TTFT/TPOT-style timing |
| Paged KV simulation | `02_paged_kv/` | Logical blocks, physical blocks, block tables, scattered KV reads |
| Triton fundamentals | `03_triton_kernels/vector_add.py`, `matmul.py` | Program IDs, offsets, masks, strides, blocked matmul |
| Fused row/element kernels | `softmax.py`, `causal_softmax.py`, `rmsnorm.py`, `swiglu.py`, `rope.py` | Fusion, memory traffic, row-wise reductions, real LLM ops |
| FlashAttention | `04_flash_attention/` | Online softmax, tiled Q/K/V streaming, no `[T,T]` materialization |
| PagedAttention decode | `05_paged_attention/paged_decode.py` | Block-table lookup, scattered physical KV reads, decode-time attention |
| Benchmarks | `benchmarks/results.md` | Tesla T4 measurements collected during development |

---

## Benchmark highlights

Benchmarks were run on a **Tesla T4** during development. Exact timings vary by GPU, CUDA stack, PyTorch/Triton versions, dtype, and shape. These numbers are meant as learning artifacts, not production claims.

| Kernel | Best observed result | Key insight |
|---|---:|---|
| RMSNorm | ~3.3x to 3.5x vs naive PyTorch | Fuse square, reduction, rsqrt, scale, weight multiply |
| Fused SwiGLU activation | ~1.68x vs composed PyTorch | Fuse `silu(gate) * up`; keep GEMMs in cuBLAS |
| RoPE | ~5x to 6.5x vs PyTorch slicing baseline | Pairwise rotation is layout-sensitive and highly fusible |
| Causal softmax | Up to ~3.3x on larger T | Fuse causal masking into softmax, avoid masked-score materialization |
| FlashAttention-style forward | ~1.11x best FP32 config on T4 | Online softmax avoids a 64 MB score matrix at `B=1,H=16,T=1024,D=64` |
| PagedAttention-style decode | ~2.14x smaller decode case, ~36% KV memory savings | Block-table indirection enables scattered physical KV reads |

The most important result is conceptual: these kernels make the memory path explicit.

---

## Core conceptual distinctions

### FlashAttention vs PagedAttention

**FlashAttention** is an attention-compute optimization. It avoids storing full `[T, T]` scores and probabilities by streaming K/V tiles and maintaining online softmax state:

```text
m   = running max per query row
l   = running softmax denominator per query row
acc = running output numerator per query row
out = acc / l
```

**PagedAttention** is a serving-memory layout optimization. It avoids requiring each request's KV cache to be physically contiguous:

```text
logical token position -> logical block -> block table -> physical block -> K/V read
```

### When Triton helps

Triton helped most for operations where a naive PyTorch expression creates intermediate tensors or multiple memory passes:

- RMSNorm
- RoPE
- SwiGLU activation
- causal masked softmax

Triton did **not** beat cuBLAS-style matmul in this repo. That is expected. GEMM is one of the most optimized operations in the CUDA ecosystem.

---

## Repo structure

```text
inference-kernels/
├── README.md
├── requirements.txt
├── 01_kv_cache/
│   ├── tiny_gpt.py
│   ├── cached_generation.py
│   └── benchmark.py
├── 02_paged_kv/
│   ├── block_manager.py
│   └── paged_cache_demo.py
├── 03_triton_kernels/
│   ├── vector_add.py
│   ├── matmul.py
│   ├── softmax.py
│   ├── causal_softmax.py
│   ├── rmsnorm.py
│   ├── swiglu.py
│   └── rope.py
├── 04_flash_attention/
│   ├── online_softmax.py
│   └── flash_attention.py
├── 05_paged_attention/
│   └── paged_decode.py
├── benchmarks/
│   └── results.md
└── scripts/
    └── check_syntax.py
```

---

## Setup

Use a CUDA machine with PyTorch and Triton installed. Colab with a T4 works for most scripts.

```bash
pip install -r requirements.txt
```

Check syntax for all files:

```bash
python scripts/check_syntax.py
```

Run individual scripts:

```bash
python 03_triton_kernels/rmsnorm.py
python 03_triton_kernels/swiglu.py
python 03_triton_kernels/rope.py
python 04_flash_attention/flash_attention.py
python 05_paged_attention/paged_decode.py
```

---

## Learning path

The repo is ordered to build intuition:

1. **KV cache**: prefill, decode, cached generation, KV memory formula.
2. **Paged KV simulation**: physical blocks, logical blocks, request block tables.
3. **Triton basics**: vector add, masks, program IDs, blocked matmul.
4. **Fused kernels**: softmax, causal softmax, RMSNorm, SwiGLU activation, RoPE.
5. **FlashAttention**: online softmax and tiled attention without `[T,T]` intermediate matrices.
6. **PagedAttention decode**: block-table lookup over scattered KV blocks.

---

## Interview-ready explanations

### Why is decode memory-bound?

Decode usually processes one new token per request. The model must read weights and read all cached K/V for attention, but the batch/token dimension is small compared with prefill. This makes memory bandwidth and KV-cache layout central bottlenecks.

### Why does kernel fusion help?

Fusion helps when separate PyTorch ops read/write large intermediate tensors. A fused Triton kernel keeps intermediate values in registers and writes only the final result. RMSNorm, RoPE, SwiGLU activation, and causal masked softmax are good examples.

### Why not write your own GEMM?

Because GEMM is compute-heavy and vendor libraries are heavily optimized for tensor cores, tiling, memory hierarchy, and scheduling. Custom kernels are more valuable around GEMMs: fusing activations, normalization, position encodings, quantization/dequantization, and custom attention layouts.

### How does FlashAttention work?

It streams K/V tiles, computes score tiles in SRAM/registers, applies online softmax, accumulates the output, and never writes the full `[T,T]` score/probability matrices to global memory.

### How does PagedAttention work?

Each request has a block table mapping logical KV blocks to physical KV blocks. Decode-time attention reads K/V through this block table, allowing non-contiguous KV allocation and reduced fragmentation/padding waste.

---

## Current limitations

This is a learning repo, not a production inference engine.

- Kernels are forward-only.
- FlashAttention implementation is simplified and lacks production optimizations like causal block skipping, software pipelining, advanced scheduling, and tuned tensor-core paths.
- PagedAttention decode kernel demonstrates block-table indirection but does not implement a full continuous batching scheduler.
- Quantization/dequantization kernels are planned but not included yet.
- Benchmarks are from a Tesla T4 development run and should be re-run on the target GPU.

---

## Next planned additions

- Int8/int4 dequantization + matmul kernel.
- Continuous batching simulator.
- Speculative decoding demo.
- Mini inference server/capstone that ties KV cache, paged allocation, scheduling, and decode together.

---

## Author

Anay Dongre

