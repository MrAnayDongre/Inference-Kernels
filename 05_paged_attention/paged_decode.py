"""Decode-time PagedAttention-style KV-cache read kernel in Triton.

One Triton program owns one (request, head) pair. It reads K/V through a
block table, runs online softmax, and stores one output vector.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def paged_attention_decode_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    out_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    sm_scale: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid - b * H

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    q_base = (b * H + h) * D
    q = tl.load(q_ptr + q_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    seq_len = tl.load(seq_lens_ptr + b)
    num_logical_blocks = tl.cdiv(seq_len, BLOCK_SIZE)

    m = tl.full((), -float("inf"), dtype=tl.float32)
    l = tl.full((), 0.0, dtype=tl.float32)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    token_offsets = tl.arange(0, BLOCK_SIZE)

    for logical_block in range(0, MAX_BLOCKS):
        block_valid = logical_block < num_logical_blocks

        physical_block = tl.load(
            block_tables_ptr + b * MAX_BLOCKS + logical_block,
            mask=block_valid,
            other=0,
        )

        logical_token_positions = logical_block * BLOCK_SIZE + token_offsets
        token_mask = logical_token_positions < seq_len

        k_ptrs = (
            k_cache_ptr
            + physical_block * BLOCK_SIZE * H * D
            + token_offsets[:, None] * H * D
            + h * D
            + offs_d[None, :]
        )
        k_mask = token_mask[:, None] & d_mask[None, :] & block_valid
        k = tl.load(k_ptrs, mask=k_mask, other=0.0).to(tl.float32)

        v_ptrs = (
            v_cache_ptr
            + physical_block * BLOCK_SIZE * H * D
            + token_offsets[:, None] * H * D
            + h * D
            + offs_d[None, :]
        )
        v = tl.load(v_ptrs, mask=k_mask, other=0.0).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1) * sm_scale
        scores = tl.where(token_mask & block_valid, scores, -float("inf"))

        block_m = tl.max(scores, axis=0)
        m_new = tl.maximum(m, block_m)
        alpha = tl.exp(m - m_new)
        p = tl.exp(scores - m_new)

        l_new = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)

        m = m_new
        l = l_new

    out = acc / l
    out_base = (b * H + h) * D
    tl.store(out_ptr + out_base + offs_d, out, mask=d_mask)


def paged_attention_decode_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    assert q.is_cuda and k_cache.is_cuda and v_cache.is_cuda
    assert block_tables.is_cuda and seq_lens.is_cuda
    assert q.dim() == 3
    assert k_cache.dim() == 4
    assert v_cache.shape == k_cache.shape
    assert q.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous()
    assert block_tables.is_contiguous() and seq_lens.is_contiguous()
    assert block_tables.dtype == torch.int32
    assert seq_lens.dtype == torch.int32

    B, H, D = q.shape
    _, block_size, cache_h, cache_d = k_cache.shape
    assert cache_h == H and cache_d == D
    assert block_size in [8, 16, 32]
    assert D <= 128
    assert torch.all(seq_lens > 0)

    max_blocks = block_tables.shape[1]
    block_d = triton.next_power_of_2(D)
    sm_scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)

    paged_attention_decode_kernel[(B * H,)](
        q,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        out,
        H,
        D,
        max_blocks,
        block_size,
        block_d,
        sm_scale,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def paged_attention_reference(q, k_cache, v_cache, block_tables, seq_lens):
    B, H, D = q.shape
    _, block_size, _, _ = k_cache.shape
    out = torch.empty_like(q)

    for b in range(B):
        seq_len = int(seq_lens[b].item())
        num_logical_blocks = math.ceil(seq_len / block_size)
        k_chunks = []
        v_chunks = []
        for logical_block in range(num_logical_blocks):
            physical_block = int(block_tables[b, logical_block].item())
            start = logical_block * block_size
            end = min(start + block_size, seq_len)
            valid_len = end - start
            k_chunks.append(k_cache[physical_block, :valid_len])
            v_chunks.append(v_cache[physical_block, :valid_len])
        k_seq = torch.cat(k_chunks, dim=0)
        v_seq = torch.cat(v_chunks, dim=0)
        for h in range(H):
            scores = torch.matmul(k_seq[:, h, :], q[b, h, :]) / math.sqrt(D)
            probs = torch.softmax(scores, dim=0)
            out[b, h, :] = torch.matmul(probs, v_seq[:, h, :])
    return out


def contiguous_decode_attention_torch(q, k_padded, v_padded, seq_lens):
    B, H, D = q.shape
    max_seq_len = k_padded.shape[2]
    scores = torch.einsum("bhd,bhtd->bht", q, k_padded) / math.sqrt(D)
    positions = torch.arange(max_seq_len, device=q.device)[None, None, :]
    mask = positions >= seq_lens[:, None, None]
    scores = scores.masked_fill(mask, -float("inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bht,bhtd->bhd", probs, v_padded)


def create_random_paged_kv_data(B, H, D, seq_lens_list, block_size=16, extra_blocks=8, dtype=torch.float32, device="cuda"):
    assert len(seq_lens_list) == B
    max_seq_len = max(seq_lens_list)
    max_blocks = math.ceil(max_seq_len / block_size)
    required_blocks_per_request = [math.ceil(seq_len / block_size) for seq_len in seq_lens_list]
    total_required_blocks = sum(required_blocks_per_request)
    num_blocks = total_required_blocks + extra_blocks

    q = torch.randn(B, H, D, device=device, dtype=dtype).contiguous()
    k_cache = torch.zeros(num_blocks, block_size, H, D, device=device, dtype=dtype).contiguous()
    v_cache = torch.zeros_like(k_cache)
    k_padded = torch.zeros(B, H, max_seq_len, D, device=device, dtype=dtype).contiguous()
    v_padded = torch.zeros_like(k_padded)

    physical_order = torch.randperm(num_blocks, device="cpu").tolist()
    block_tables_cpu = torch.full((B, max_blocks), -1, dtype=torch.int32)
    cursor = 0

    for b in range(B):
        seq_len = seq_lens_list[b]
        num_req_blocks = required_blocks_per_request[b]
        k_seq = torch.randn(seq_len, H, D, device=device, dtype=dtype)
        v_seq = torch.randn(seq_len, H, D, device=device, dtype=dtype)
        k_padded[b, :, :seq_len, :] = k_seq.permute(1, 0, 2)
        v_padded[b, :, :seq_len, :] = v_seq.permute(1, 0, 2)

        for logical_block in range(num_req_blocks):
            physical_block = physical_order[cursor]
            cursor += 1
            block_tables_cpu[b, logical_block] = physical_block
            start = logical_block * block_size
            end = min(start + block_size, seq_len)
            valid_len = end - start
            k_cache[physical_block, :valid_len, :, :] = k_seq[start:end, :, :]
            v_cache[physical_block, :valid_len, :, :] = v_seq[start:end, :, :]

    return {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "block_tables": block_tables_cpu.to(device=device).contiguous(),
        "seq_lens": torch.tensor(seq_lens_list, device=device, dtype=torch.int32).contiguous(),
        "k_padded": k_padded,
        "v_padded": v_padded,
        "num_blocks": num_blocks,
        "max_blocks": max_blocks,
        "block_size": block_size,
        "seq_lens_list": seq_lens_list,
    }


def benchmark_ms(fn, warmup=10, repeat=50):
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


def run_single_correctness_test(B, H, D, seq_lens_list, block_size=16, dtype=torch.float32):
    data = create_random_paged_kv_data(B, H, D, seq_lens_list, block_size, extra_blocks=8, dtype=dtype)
    out_triton = paged_attention_decode_triton(data["q"], data["k_cache"], data["v_cache"], data["block_tables"], data["seq_lens"])
    out_paged_ref = paged_attention_reference(data["q"], data["k_cache"], data["v_cache"], data["block_tables"], data["seq_lens"])
    out_contig_ref = contiguous_decode_attention_torch(data["q"], data["k_padded"], data["v_padded"], data["seq_lens"])
    max_error_paged = (out_triton.float() - out_paged_ref.float()).abs().max().item()
    max_error_contig = (out_triton.float() - out_contig_ref.float()).abs().max().item()
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (5e-2, 5e-2)
    correct_paged = torch.allclose(out_triton, out_paged_ref, atol=atol, rtol=rtol)
    correct_contig = torch.allclose(out_triton, out_contig_ref, atol=atol, rtol=rtol)
    print("-" * 80)
    print(f"B={B}, H={H}, D={D}, block_size={block_size}, dtype={dtype}, seq_lens={seq_lens_list}")
    print(f"max error vs paged: {max_error_paged:.6e} correct? {correct_paged}")
    print(f"max error vs contig: {max_error_contig:.6e} correct? {correct_contig}")
    print("block table sample:")
    print(data["block_tables"][: min(B, 4)].detach().cpu())
    return bool(correct_paged and correct_contig)


def test_paged_attention_correctness():
    tests = [
        (4, 4, 64, [17, 32, 65, 128], 16, torch.float32),
        (3, 8, 64, [1, 15, 16], 16, torch.float32),
        (2, 4, 80, [19, 64], 16, torch.float32),
        (4, 4, 64, [17, 32, 65, 128], 16, torch.float16),
    ]
    all_ok = True
    print("=" * 80)
    print("PAGEDATTENTION-STYLE DECODE CORRECTNESS TESTS")
    print("=" * 80)
    for args in tests:
        all_ok = run_single_correctness_test(*args) and all_ok
    print("ALL CORRECT?", all_ok)
    return all_ok


def benchmark_paged_attention_decode(B=16, H=8, D=64, min_seq_len=128, max_seq_len=512, block_size=16, dtype=torch.float32, repeat=100):
    seq_lens_list = torch.randint(low=min_seq_len, high=max_seq_len + 1, size=(B,), device="cpu").tolist()
    data = create_random_paged_kv_data(B, H, D, seq_lens_list, block_size, extra_blocks=32, dtype=dtype)

    out_triton = paged_attention_decode_triton(data["q"], data["k_cache"], data["v_cache"], data["block_tables"], data["seq_lens"])
    out_torch = contiguous_decode_attention_torch(data["q"], data["k_padded"], data["v_padded"], data["seq_lens"])
    max_error = (out_triton.float() - out_torch.float()).abs().max().item()
    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (5e-2, 5e-2)
    correct = torch.allclose(out_triton, out_torch, atol=atol, rtol=rtol)

    triton_ms = benchmark_ms(lambda: paged_attention_decode_triton(data["q"], data["k_cache"], data["v_cache"], data["block_tables"], data["seq_lens"]), repeat=repeat)
    torch_ms = benchmark_ms(lambda: contiguous_decode_attention_torch(data["q"], data["k_padded"], data["v_padded"], data["seq_lens"]), repeat=repeat)

    elem_size = torch.empty((), device="cuda", dtype=dtype).element_size()
    max_seq = max(seq_lens_list)
    required_blocks = sum(math.ceil(s / block_size) for s in seq_lens_list)
    allocated_blocks = data["num_blocks"]
    padded_kv_bytes = 2 * B * max_seq * H * D * elem_size
    used_paged_kv_bytes = 2 * required_blocks * block_size * H * D * elem_size
    allocated_paged_kv_bytes = 2 * allocated_blocks * block_size * H * D * elem_size
    savings_vs_padded = 100.0 * (1.0 - used_paged_kv_bytes / padded_kv_bytes)

    print("=" * 80)
    print("PAGEDATTENTION-STYLE DECODE BENCHMARK")
    print(f"B={B}, H={H}, D={D}, dtype={dtype}, block_size={block_size}")
    print(f"seq_len range: [{min(seq_lens_list)}, {max(seq_lens_list)}]")
    print(f"Correct? {correct} Max error: {max_error:.6e}")
    print(f"PyTorch contiguous decode: {torch_ms:.4f} ms")
    print(f"Triton paged decode:      {triton_ms:.4f} ms")
    print(f"Speedup:                  {torch_ms / triton_ms:.2f}x")
    print(f"Padded KV memory:         {padded_kv_bytes / 1024 / 1024:.2f} MB")
    print(f"Used paged KV memory:     {used_paged_kv_bytes / 1024 / 1024:.2f} MB")
    print(f"Allocated paged KV memory:{allocated_paged_kv_bytes / 1024 / 1024:.2f} MB")
    print(f"Savings vs padded:        {savings_vs_padded:.2f}%")
    print("=" * 80)
    return {
        "correct": correct,
        "max_error": max_error,
        "torch_ms": torch_ms,
        "triton_ms": triton_ms,
        "speedup": torch_ms / triton_ms,
        "savings_vs_padded": savings_vs_padded,
    }


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    print("GPU:", torch.cuda.get_device_name(0))
    torch.manual_seed(0)
    test_paged_attention_correctness()
    benchmark_paged_attention_decode(B=8, H=8, D=64, min_seq_len=64, max_seq_len=256, dtype=torch.float32, repeat=100)
    benchmark_paged_attention_decode(B=16, H=8, D=64, min_seq_len=128, max_seq_len=512, dtype=torch.float32, repeat=100)
    benchmark_paged_attention_decode(B=16, H=8, D=64, min_seq_len=128, max_seq_len=512, dtype=torch.float16, repeat=100)
