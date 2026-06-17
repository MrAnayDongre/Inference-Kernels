"""Cached vs naive generation demo for TinyGPT."""

from __future__ import annotations

import time

import torch

from tiny_gpt import TinyGPT, TinyGPTConfig, generate_cached, generate_naive


def main() -> None:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = TinyGPTConfig(vocab_size=1000, block_size=160, n_layers=4, n_heads=4, n_embd=128)
    model = TinyGPT(cfg).to(device)
    prompt = torch.randint(0, cfg.vocab_size, (1, 32), device=device)
    max_new_tokens = 64

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    naive = generate_naive(model, prompt.clone(), max_new_tokens)
    if device == "cuda":
        torch.cuda.synchronize()
    naive_s = time.perf_counter() - t0

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    cached = generate_cached(model, prompt.clone(), max_new_tokens)
    if device == "cuda":
        torch.cuda.synchronize()
    cached_s = time.perf_counter() - t0

    print("outputs equal?", torch.equal(naive, cached))
    print(f"naive total:  {naive_s:.4f}s")
    print(f"cached total: {cached_s:.4f}s")
    print(f"speedup:      {naive_s / cached_s:.2f}x")


if __name__ == "__main__":
    main()
