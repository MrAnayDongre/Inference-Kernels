"""KV-cache memory and generation timing helper."""

from __future__ import annotations


def estimate_kv_cache_bytes(num_layers: int, batch_size: int, sequence_length: int, hidden_dim: int, bytes_per_elem: int) -> int:
    return 2 * num_layers * batch_size * sequence_length * hidden_dim * bytes_per_elem


def format_bytes(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


if __name__ == "__main__":
    size = estimate_kv_cache_bytes(
        num_layers=32,
        batch_size=8,
        sequence_length=2048,
        hidden_dim=4096,
        bytes_per_elem=2,
    )
    print("KV cache estimate:", format_bytes(size))
