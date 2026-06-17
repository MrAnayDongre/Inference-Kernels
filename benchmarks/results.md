# Benchmark Results

All benchmark numbers below were collected during development on a **Tesla T4**. They are included as reproducibility notes and should be re-run on any target machine.

## Fused kernels

### RMSNorm

| Shape | dtype | PyTorch | Triton | Speedup | Triton effective bandwidth |
|---|---:|---:|---:|---:|---:|
| `[4096,4096]` | fp32 | ~1.96-1.98 ms | ~0.58-0.59 ms | ~3.3x-3.4x | ~341-346 GB/s |
| `[1024,768]` | fp32 | ~0.099 ms | ~0.028 ms | ~3.56x | ~341 GB/s |
| `[2048,8192]` | fp32 | ~1.95 ms | ~0.585 ms | ~3.34x | ~344 GB/s |

Takeaway: RMSNorm is a strong fusion target because naive PyTorch materializes/interleaves multiple operations: square, reduce, rsqrt, scale, weight multiply.

### SwiGLU activation

| Shape | dtype | PyTorch | Triton | Speedup | Triton effective bandwidth |
|---|---:|---:|---:|---:|---:|
| `[4096,11008]` | fp32 | ~3.77 ms | ~2.24 ms | ~1.68x | ~241 GB/s |
| `[1024,3072]` | fp32 | ~0.267 ms | ~0.159 ms | ~1.68x | ~238 GB/s |
| `[8192,11008]` | fp32 | ~7.56 ms | ~4.47 ms | ~1.69x | ~242 GB/s |

Takeaway: fuse `silu(gate) * up`, but keep GEMMs in cuBLAS/cuBLASLt.

### RoPE

| Shape | dtype | PyTorch | Triton | Speedup | Triton effective bandwidth |
|---|---:|---:|---:|---:|---:|
| `[4096,32,128]` | fp32 | ~3.8 ms | ~0.58 ms | ~6.5x | ~345 GB/s |
| `[1024,32,128]` | fp32 | ~0.97 ms | ~0.15 ms | ~6.56x | ~341 GB/s |
| `[4096,32,80]` | fp32 | ~2.40 ms | ~0.48 ms | ~5.0x | ~263 GB/s |

Takeaway: RoPE is a simple but layout-sensitive pairwise transform, making it a strong Triton fusion target.

## FlashAttention-style forward

Correctness passed for:

- FP32 causal
- FP32 non-causal
- T4-safe `D=80` case
- FP16 causal/non-causal after matching `tl.dot` operand dtypes

Representative benchmark:

| Shape | Blocks | dtype | PyTorch | Triton | Speedup | Score matrix avoided |
|---|---|---:|---:|---:|---:|---:|
| `B=1,H=8,T=256,D=64` | `BM=16,BN=64` | fp32 | ~0.202 ms | ~0.380 ms | ~0.53x | 2 MB |
| `B=1,H=8,T=512,D=64` | `BM=16,BN=64` | fp32 | ~0.716 ms | ~1.316 ms | ~0.54x | 8 MB |
| `B=1,H=8,T=1024,D=64` | `BM=16,BN=64` | fp32 | ~2.21 ms | ~2.70-3.14 ms | ~0.72x-0.82x | 32 MB |
| `B=1,H=16,T=1024,D=64` | `BM=32,BN=64` | fp32 | ~3.64 ms | ~3.29 ms | ~1.11x | 64 MB |

Best T4-safe config observed for `B=1,H=16,T=1024,D=64`:

```text
BLOCK_M=32, BLOCK_N=64
PyTorch: ~3.64 ms
Triton:  ~3.29 ms
Speedup: ~1.11x
```

Takeaway: the learning kernel implements online softmax and avoids `[T,T]` materialization. Production FlashAttention requires additional optimizations: causal block skipping, pipelining, occupancy tuning, and better tensor-core paths.

## PagedAttention-style decode

Correctness passed against both paged and contiguous references for:

- variable sequence lengths
- scattered physical block tables
- `D=64`, `D=80`
- FP32, FP16
- edge cases like sequence lengths `1`, `15`, and `16`

Benchmarks:

| Shape | dtype | PyTorch contiguous | Triton paged | Speedup | KV memory savings |
|---|---:|---:|---:|---:|---:|
| `B=8,H=8,D=64`, seq range `[67,216]` | fp32 | ~0.276 ms | ~0.129 ms | ~2.14x | ~36% |
| `B=16,H=8,D=64`, seq range `[136,475]` | fp32 | ~0.277 ms | ~0.281 ms | ~0.99x | ~31% |
| `B=16,H=8,D=64`, seq range `[136,475]` | fp16 | ~0.232 ms | ~0.371 ms | ~0.63x | ~31% |

Takeaway: PagedAttention decode demonstrates the serving-side KV cache layout optimization: block-table lookup enables scattered physical KV reads while reducing padding/fragmentation waste.
