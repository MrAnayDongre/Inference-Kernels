"""Python-only PagedAttention read-path demo."""

from __future__ import annotations

import math

import torch

from block_manager import KVBlockManager


class FakeKVCache:
    def __init__(self, num_blocks: int, block_size: int, num_heads: int, head_dim: int, device: str = "cpu"):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.k_cache = torch.zeros(num_blocks, block_size, num_heads, head_dim, device=device)
        self.v_cache = torch.zeros_like(self.k_cache)

    def write_token(self, physical_block: int, offset: int, k_value: torch.Tensor, v_value: torch.Tensor) -> None:
        assert k_value.shape == (self.num_heads, self.head_dim)
        assert v_value.shape == (self.num_heads, self.head_dim)
        self.k_cache[physical_block, offset] = k_value
        self.v_cache[physical_block, offset] = v_value

    def read_token(self, physical_block: int, offset: int):
        return self.k_cache[physical_block, offset], self.v_cache[physical_block, offset]


def write_request_sequence(manager: KVBlockManager, cache: FakeKVCache, request_id: str, k_seq: torch.Tensor, v_seq: torch.Tensor) -> None:
    assert k_seq.shape == v_seq.shape
    for logical_idx in range(k_seq.shape[0]):
        loc = manager.get_token_location(request_id, logical_idx)
        cache.write_token(loc.physical_block, loc.offset, k_seq[logical_idx], v_seq[logical_idx])


def read_request_sequence(manager: KVBlockManager, cache: FakeKVCache, request_id: str):
    seq_len = manager.request_lengths[request_id]
    k_values, v_values = [], []
    for logical_idx in range(seq_len):
        loc = manager.get_token_location(request_id, logical_idx)
        k, v = cache.read_token(loc.physical_block, loc.offset)
        k_values.append(k)
        v_values.append(v)
    return torch.stack(k_values), torch.stack(v_values)


def paged_attention_one_request(manager: KVBlockManager, cache: FakeKVCache, request_id: str, q: torch.Tensor):
    k_seq, v_seq = read_request_sequence(manager, cache, request_id)
    scores = torch.einsum("hd,thd->ht", q, k_seq) / math.sqrt(cache.head_dim)
    attn = torch.softmax(scores, dim=-1)
    out = torch.einsum("ht,thd->hd", attn, v_seq)
    return out, attn


def main() -> None:
    torch.manual_seed(0)
    manager = KVBlockManager(num_blocks=16, block_size=4)
    manager.create_request("A")
    manager.append_tokens("A", 16)

    # Force scattered physical block table.
    manager.block_tables["A"] = [7, 0, 11, 9]

    cache = FakeKVCache(num_blocks=16, block_size=4, num_heads=2, head_dim=4)
    k_seq = torch.randn(16, 2, 4)
    v_seq = torch.randn(16, 2, 4)
    write_request_sequence(manager, cache, "A", k_seq, v_seq)

    q = torch.randn(2, 4)
    out_paged, attn_paged = paged_attention_one_request(manager, cache, "A", q)

    scores_ref = torch.einsum("hd,thd->ht", q, k_seq) / math.sqrt(4)
    attn_ref = torch.softmax(scores_ref, dim=-1)
    out_ref = torch.einsum("ht,thd->hd", attn_ref, v_seq)

    print("block table:", manager.get_block_table("A"))
    print("attention equal?", torch.allclose(attn_paged, attn_ref))
    print("output equal?", torch.allclose(out_paged, out_ref))


if __name__ == "__main__":
    main()
