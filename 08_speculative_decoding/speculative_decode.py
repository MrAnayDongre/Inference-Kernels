from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch


@dataclass
class SpecDecodeStats:
    generated_tokens: int = 0
    proposed_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    rejected_draft_tokens: int = 0
    target_forwards: int = 0
    draft_forwards: int = 0
    elapsed_ms: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.proposed_draft_tokens == 0:
            return 0.0
        return self.accepted_draft_tokens / self.proposed_draft_tokens

    @property
    def target_tokens_per_forward(self) -> float:
        if self.target_forwards == 0:
            return 0.0
        return self.generated_tokens / self.target_forwards


class ToyBigramLM:
    """
    Tiny CPU-only bigram language model.

    For each input token t, the model returns logits for the next token.

    input_ids: [T]
    output:    [T, vocab_size]

    logits[i] predicts token i+1 from input_ids[i].
    """

    def __init__(self, transition_logits: torch.Tensor, name: str):
        assert transition_logits.ndim == 2
        assert transition_logits.shape[0] == transition_logits.shape[1]

        self.transition_logits = transition_logits.float().contiguous()
        self.vocab_size = transition_logits.shape[0]
        self.name = name

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.long()
        return self.transition_logits[input_ids]

    def greedy_next(self, input_ids: list[int]) -> int:
        x = torch.tensor(input_ids, dtype=torch.long)
        logits = self.forward(x)
        return int(torch.argmax(logits[-1]).item())


def build_toy_models(
    vocab_size: int = 128,
    seed: int = 0,
    draft_noise: float = 0.35,
    corrupt_frac: float = 0.15,
) -> tuple[ToyBigramLM, ToyBigramLM]:
    """
    Build a target model and a smaller/noisier draft model.

    The target has a strong preferred next-token transition per token.
    The draft is mostly similar, but some rows are intentionally corrupted.
    This creates a realistic mix of accepted and rejected draft tokens.
    """

    generator = torch.Generator().manual_seed(seed)

    target_logits = torch.randn(
        vocab_size,
        vocab_size,
        generator=generator,
        dtype=torch.float32,
    ) * 0.25

    for token in range(vocab_size):
        main_next = (token * 17 + 23) % vocab_size
        alt_next = (token * 31 + 7) % vocab_size

        target_logits[token, main_next] += 6.0
        target_logits[token, alt_next] += 2.0

    draft_logits = target_logits.clone()
    draft_logits += torch.randn(
        vocab_size,
        vocab_size,
        generator=generator,
        dtype=torch.float32,
    ) * draft_noise

    num_corrupt = int(vocab_size * corrupt_frac)
    corrupt_rows = torch.randperm(vocab_size, generator=generator)[:num_corrupt]

    for token in corrupt_rows.tolist():
        wrong_next = (token * 13 + 11) % vocab_size
        draft_logits[token] -= 1.0
        draft_logits[token, wrong_next] += 7.0

    target = ToyBigramLM(target_logits, name="target")
    draft = ToyBigramLM(draft_logits, name="draft")
    return target, draft


def generate_target_greedy(
    target: ToyBigramLM,
    prompt: list[int],
    max_new_tokens: int,
) -> tuple[list[int], int]:
    """
    Baseline greedy decoding.

    This uses one target forward per generated token.
    """

    seq = list(prompt)
    target_forwards = 0

    for _ in range(max_new_tokens):
        next_token = target.greedy_next(seq)
        target_forwards += 1
        seq.append(next_token)

    return seq, target_forwards


def propose_draft_tokens(
    draft: ToyBigramLM,
    prefix: list[int],
    k: int,
) -> tuple[list[int], int]:
    """
    Draft model proposes k tokens autoregressively.

    The draft model is assumed cheaper than the target model, but we still
    count draft forwards for transparency.
    """

    proposed: list[int] = []
    seq = list(prefix)
    draft_forwards = 0

    for _ in range(k):
        next_token = draft.greedy_next(seq)
        draft_forwards += 1
        proposed.append(next_token)
        seq.append(next_token)

    return proposed, draft_forwards


def speculative_decode_greedy(
    target: ToyBigramLM,
    draft: ToyBigramLM,
    prompt: list[int],
    max_new_tokens: int,
    draft_k: int,
    add_bonus_token: bool = True,
    verbose: bool = False,
) -> tuple[list[int], SpecDecodeStats]:
    """
    Greedy speculative decoding demo.

    Loop:
      1. Draft proposes k tokens.
      2. Target verifies those k tokens in one forward pass.
      3. Accept matching draft tokens.
      4. On first mismatch, append target token instead.
      5. If all draft tokens are accepted, optionally append one bonus target token.

    This mirrors the control flow of speculative decoding, but uses greedy
    argmax matching instead of stochastic accept/reject sampling.
    """

    seq = list(prompt)
    stats = SpecDecodeStats()

    start_time = time.perf_counter()

    while stats.generated_tokens < max_new_tokens:
        remaining = max_new_tokens - stats.generated_tokens
        k = min(draft_k, remaining)

        old_len = len(seq)

        draft_tokens, draft_forwards = propose_draft_tokens(draft, seq, k)
        stats.draft_forwards += draft_forwards
        stats.proposed_draft_tokens += len(draft_tokens)

        verify_input = torch.tensor(seq + draft_tokens, dtype=torch.long)
        target_logits = target.forward(verify_input)
        stats.target_forwards += 1

        all_accepted = True
        accepted_this_round = 0

        for i, draft_token in enumerate(draft_tokens):
            # Target prediction for token at position old_len + i.
            # The context token is at index old_len - 1 + i.
            target_pos = old_len - 1 + i
            target_token = int(torch.argmax(target_logits[target_pos]).item())

            if draft_token == target_token:
                seq.append(draft_token)
                stats.accepted_draft_tokens += 1
                stats.generated_tokens += 1
                accepted_this_round += 1

                if verbose:
                    print(f"ACCEPT draft token {draft_token}")

                if stats.generated_tokens >= max_new_tokens:
                    break
            else:
                seq.append(target_token)
                stats.rejected_draft_tokens += 1
                stats.generated_tokens += 1
                all_accepted = False

                if verbose:
                    print(
                        f"REJECT draft token {draft_token}; "
                        f"use target token {target_token}"
                    )

                break

        if (
            add_bonus_token
            and all_accepted
            and accepted_this_round == len(draft_tokens)
            and stats.generated_tokens < max_new_tokens
        ):
            # If target accepted all k draft tokens, we can also use the target
            # prediction after the final draft token.
            bonus_pos = old_len + len(draft_tokens) - 1
            bonus_token = int(torch.argmax(target_logits[bonus_pos]).item())

            seq.append(bonus_token)
            stats.generated_tokens += 1

            if verbose:
                print(f"BONUS target token {bonus_token}")

    stats.elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return seq, stats


def print_report(
    prompt: list[int],
    target_seq: list[int],
    spec_seq: list[int],
    baseline_target_forwards: int,
    stats: SpecDecodeStats,
) -> None:
    generated_target = target_seq[len(prompt) :]
    generated_spec = spec_seq[len(prompt) :]

    outputs_match = generated_target == generated_spec

    print("=" * 80)
    print("Speculative decoding demo")
    print("=" * 80)
    print(f"Prompt length: {len(prompt)}")
    print(f"Generated tokens: {stats.generated_tokens}")
    print(f"Outputs match target greedy: {outputs_match}")
    print()

    print("Target-only baseline")
    print(f"Target forwards: {baseline_target_forwards}")
    print(f"Tokens per target forward: {len(generated_target) / baseline_target_forwards:.2f}")
    print()

    print("Speculative decoding")
    print(f"Target forwards: {stats.target_forwards}")
    print(f"Draft forwards: {stats.draft_forwards}")
    print(f"Proposed draft tokens: {stats.proposed_draft_tokens}")
    print(f"Accepted draft tokens: {stats.accepted_draft_tokens}")
    print(f"Rejected draft tokens: {stats.rejected_draft_tokens}")
    print(f"Acceptance rate: {100.0 * stats.acceptance_rate:.2f}%")
    print(f"Tokens per target forward: {stats.target_tokens_per_forward:.2f}")
    print(f"Target forward reduction: {baseline_target_forwards / stats.target_forwards:.2f}x")
    print(f"Elapsed CPU time: {stats.elapsed_ms:.2f} ms")
    print()

    print("Interpretation")
    print(
        "Speculative decoding is useful when the draft model predicts tokens "
        "that the target model would also choose. Higher acceptance means fewer "
        "target forwards per generated token. If acceptance is low, the target "
        "keeps rejecting draft tokens and the speedup collapses."
    )
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=128)
    parser.add_argument("--prompt-len", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--draft-k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draft-noise", type=float, default=0.35)
    parser.add_argument("--corrupt-frac", type=float, default=0.15)
    parser.add_argument("--no-bonus-token", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    target, draft = build_toy_models(
        vocab_size=args.vocab_size,
        seed=args.seed,
        draft_noise=args.draft_noise,
        corrupt_frac=args.corrupt_frac,
    )

    prompt = [
        int(x)
        for x in torch.randint(
            low=0,
            high=args.vocab_size,
            size=(args.prompt_len,),
            generator=torch.Generator().manual_seed(args.seed + 123),
        ).tolist()
    ]

    target_seq, baseline_target_forwards = generate_target_greedy(
        target=target,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
    )

    spec_seq, stats = speculative_decode_greedy(
        target=target,
        draft=draft,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        draft_k=args.draft_k,
        add_bonus_token=not args.no_bonus_token,
        verbose=args.verbose,
    )

    print_report(
        prompt=prompt,
        target_seq=target_seq,
        spec_seq=spec_seq,
        baseline_target_forwards=baseline_target_forwards,
        stats=stats,
    )


if __name__ == "__main__":
    main()