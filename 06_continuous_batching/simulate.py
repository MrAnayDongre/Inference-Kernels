from __future__ import annotations

from scheduler import ContinuousBatchScheduler, StaticBatchScheduler, make_requests


def print_metrics(name: str, metrics: dict[str, float | int]) -> None:
    print("=" * 70)
    print(name)
    print("=" * 70)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")


def main() -> None:
    # Same deterministic request distribution for both schedulers.
    continuous_requests = make_requests(n=40, seed=42)
    static_requests = make_requests(n=40, seed=42)

    continuous = ContinuousBatchScheduler(
        max_batch_size=8,
        max_tokens_per_step=1024,
    )

    static = StaticBatchScheduler(
        batch_size=8,
    )

    continuous_metrics = continuous.run(continuous_requests)
    static_metrics = static.run(static_requests)

    print_metrics("Continuous batching", continuous_metrics)
    print_metrics("Static batching", static_metrics)

    latency_speedup = static_metrics["avg_latency"] / continuous_metrics["avg_latency"]
    total_time_speedup = static_metrics["total_time"] / continuous_metrics["total_time"]
    work_reduction = 100.0 * (
        1.0
        - continuous_metrics["total_tokens_processed"]
        / static_metrics["total_tokens_processed"]
    )

    print("=" * 70)
    print("Comparison")
    print("=" * 70)
    print(f"Latency speedup: {latency_speedup:.2f}x")
    print(f"Total time speedup: {total_time_speedup:.2f}x")
    print(f"Work reduction: {work_reduction:.2f}%")


if __name__ == "__main__":
    main()