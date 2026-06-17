"""Minimal KV block manager for PagedAttention-style allocation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple


@dataclass
class TokenLocation:
    physical_block: int
    offset: int


class KVBlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: Deque[int] = deque(range(num_blocks))
        self.block_tables: Dict[str, List[int]] = {}
        self.request_lengths: Dict[str, int] = {}

    def create_request(self, request_id: str) -> None:
        if request_id in self.block_tables:
            raise ValueError(f"request {request_id!r} already exists")
        self.block_tables[request_id] = []
        self.request_lengths[request_id] = 0

    def _allocate_block(self) -> int:
        if not self.free_blocks:
            raise RuntimeError("out of KV blocks")
        return self.free_blocks.popleft()

    def append_tokens(self, request_id: str, num_tokens: int) -> None:
        if request_id not in self.block_tables:
            raise ValueError(f"unknown request {request_id!r}")
        if num_tokens < 0:
            raise ValueError("num_tokens must be nonnegative")

        old_len = self.request_lengths[request_id]
        new_len = old_len + num_tokens

        old_blocks = (old_len + self.block_size - 1) // self.block_size
        new_blocks = (new_len + self.block_size - 1) // self.block_size

        for _ in range(new_blocks - old_blocks):
            self.block_tables[request_id].append(self._allocate_block())

        self.request_lengths[request_id] = new_len

    def free_request(self, request_id: str) -> None:
        if request_id not in self.block_tables:
            raise ValueError(f"unknown request {request_id!r}")
        for block in self.block_tables.pop(request_id):
            self.free_blocks.append(block)
        self.request_lengths.pop(request_id)

    def get_block_table(self, request_id: str) -> List[int]:
        return list(self.block_tables[request_id])

    def get_token_location(self, request_id: str, logical_token_idx: int) -> TokenLocation:
        if logical_token_idx < 0 or logical_token_idx >= self.request_lengths[request_id]:
            raise IndexError("logical token index out of range")
        logical_block = logical_token_idx // self.block_size
        offset = logical_token_idx % self.block_size
        return TokenLocation(self.block_tables[request_id][logical_block], offset)

    def state(self) -> Dict[str, object]:
        return {
            "num_blocks": self.num_blocks,
            "block_size": self.block_size,
            "free_blocks": list(self.free_blocks),
            "block_tables": {k: list(v) for k, v in self.block_tables.items()},
            "request_lengths": dict(self.request_lengths),
        }


if __name__ == "__main__":
    manager = KVBlockManager(num_blocks=12, block_size=4)
    manager.create_request("A")
    manager.append_tokens("A", 10)
    manager.create_request("B")
    manager.append_tokens("B", 6)
    print(manager.state())
    print("A token 7 ->", manager.get_token_location("A", 7))
    manager.free_request("A")
    print(manager.state())
