from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import statistics


WAITING = "WAITING"
PREFILL = "PREFILL"
DECODING = "DECODING"
FINISHED = "FINISHED"


@dataclass
class Request:
    """A simulated LLM serving request.

    hidden_actual_output_len is simulator-only. A real scheduler would not know
    the true output length upfront; it would only know max_new_tokens and would
    discover completion through EOS/stop/max-token limits during decode.
    """

    id: int
    arrival_time: int
    prompt_len: int
    max_new_tokens: int
    hidden_actual_output_len: int

    generated_tokens: int = 0
    status: str = WAITING
    start_time: int | None = None
    finish_time: int | None = None
    prefill_done: bool = False


def make_requests(n: int = 40, seed: int = 42) -> list[Request]:
    """Create deterministic synthetic requests for the simulator."""

    random.seed(seed)
    requests: list[Request] = []

    for request_id in range(n):
        max_new_tokens = random.randint(16, 96)
        hidden_actual_output_len = random.randint(1, max_new_tokens)

        requests.append(
            Request(
                id=request_id,
                arrival_time=random.randint(0, 40),
                prompt_len=random.randint(16, 512),
                max_new_tokens=max_new_tokens,
                hidden_actual_output_len=hidden_actual_output_len,
            )
        )

    return sorted(requests, key=lambda request: request.arrival_time)


def percentile(values: list[int | float], p: float) -> int | float:
    """Simple nearest-rank percentile for small simulator lists."""

    if not values:
        return 0

    values_sorted = sorted(values)
    index = max(0, min(len(values_sorted) - 1, int(p * len(values_sorted)) - 1))
    return values_sorted[index]


class ContinuousBatchScheduler:
    """A simple CPU-only continuous batching simulator.

    The scheduler models the important serving behavior:

    - New requests enter a waiting queue.
    - Requests are admitted into the active batch when capacity is available.
    - Prefill runs once per request and creates KV cache.
    - Decode runs repeatedly, one generated token per active decoding request.
    - Finished requests are evicted immediately.
    - Newly waiting requests can enter freed slots.
    """

    def __init__(self, max_batch_size: int = 8, max_tokens_per_step: int = 1024):
        self.max_batch_size = max_batch_size
        self.max_tokens_per_step = max_tokens_per_step

        self.time = 0
        self.waiting: deque[Request] = deque()
        self.active: list[Request] = []
        self.completed: list[Request] = []

        self.total_tokens_processed = 0
        self.step_logs: list[dict[str, int]] = []

    def add_arrivals(self, pending_requests: list[Request]) -> None:
        """Move newly arrived requests into the waiting queue."""

        while pending_requests and pending_requests[0].arrival_time <= self.time:
            self.waiting.append(pending_requests.pop(0))

    def admit(self) -> None:
        """Move waiting requests into the active batch while capacity exists."""

        while self.waiting and len(self.active) < self.max_batch_size:
            request = self.waiting.popleft()
            request.status = PREFILL
            request.start_time = self.time
            self.active.append(request)

    def prefill(self) -> None:
        """Run prefill for admitted requests under a simple token budget."""

        budget = self.max_tokens_per_step

        for request in self.active:
            if request.status != PREFILL:
                continue

            if request.prompt_len > budget:
                continue

            budget -= request.prompt_len
            self.total_tokens_processed += request.prompt_len

            request.prefill_done = True
            request.status = DECODING

    def decode(self) -> None:
        """Generate one token for each active decoding request."""

        decoding_requests = [
            request for request in self.active if request.status == DECODING
        ]

        for request in decoding_requests:
            request.generated_tokens += 1
            self.total_tokens_processed += 1

            hit_simulated_eos = (
                request.generated_tokens >= request.hidden_actual_output_len
            )
            hit_user_limit = request.generated_tokens >= request.max_new_tokens

            if hit_simulated_eos or hit_user_limit:
                request.status = FINISHED
                request.finish_time = self.time + 1

    def evict_finished(self) -> None:
        """Remove finished requests from the active batch."""

        still_active: list[Request] = []

        for request in self.active:
            if request.status == FINISHED:
                self.completed.append(request)
            else:
                still_active.append(request)

        self.active = still_active

    def step(self, pending_requests: list[Request]) -> None:
        """Run one scheduler iteration."""

        self.add_arrivals(pending_requests)
        self.admit()

        active_before = len(self.active)

        self.prefill()
        self.decode()
        self.evict_finished()

        active_after = len(self.active)

        self.step_logs.append(
            {
                "time": self.time,
                "waiting": len(self.waiting),
                "active_before": active_before,
                "active_after": active_after,
                "completed": len(self.completed),
            }
        )

        self.time += 1

    def run(self, requests: list[Request]) -> dict[str, float | int]:
        """Run until all requests finish."""

        pending_requests = list(requests)

        while pending_requests or self.waiting or self.active:
            self.step(pending_requests)

        return self.metrics()

    def metrics(self) -> dict[str, float | int]:
        """Return aggregate simulator metrics."""

        latencies = [
            request.finish_time - request.arrival_time
            for request in self.completed
            if request.finish_time is not None
        ]

        generated_tokens = sum(request.generated_tokens for request in self.completed)

        return {
            "total_time": self.time,
            "completed": len(self.completed),
            "total_tokens_processed": self.total_tokens_processed,
            "generated_tokens": generated_tokens,
            "tokens_per_step": self.total_tokens_processed / max(self.time, 1),
            "avg_latency": statistics.mean(latencies) if latencies else 0.0,
            "p95_latency": percentile(latencies, 0.95),
        }


class StaticBatchScheduler:
    """A simple static batching baseline.

    Static batching waits for a batch to finish as a group. Shorter requests stay
    stuck in the batch until the longest request finishes, causing wasted work.
    """

    def __init__(self, batch_size: int = 8):
        self.batch_size = batch_size

        self.time = 0
        self.completed: list[Request] = []
        self.total_tokens_processed = 0

    def run(self, requests: list[Request]) -> dict[str, float | int]:
        """Run static batching until all requests finish."""

        waiting: deque[Request] = deque(requests)

        while waiting:
            batch: list[Request] = []

            while waiting and len(batch) < self.batch_size:
                request = waiting.popleft()

                if self.time < request.arrival_time:
                    self.time = request.arrival_time

                request.start_time = self.time
                batch.append(request)

            max_prompt_len = max(request.prompt_len for request in batch)
            max_decode_len = max(request.hidden_actual_output_len for request in batch)

            # Static batching pads prompt work to the longest prompt.
            self.total_tokens_processed += len(batch) * max_prompt_len
            self.time += 1

            # Static batching keeps finished requests in the batch until the
            # longest request finishes.
            self.total_tokens_processed += len(batch) * max_decode_len
            self.time += max_decode_len

            for request in batch:
                request.generated_tokens = request.hidden_actual_output_len
                request.status = FINISHED
                request.finish_time = self.time
                self.completed.append(request)

        return self.metrics()

    def metrics(self) -> dict[str, float | int]:
        """Return aggregate simulator metrics."""

        latencies = [
            request.finish_time - request.arrival_time
            for request in self.completed
            if request.finish_time is not None
        ]

        generated_tokens = sum(request.generated_tokens for request in self.completed)

        return {
            "total_time": self.time,
            "completed": len(self.completed),
            "total_tokens_processed": self.total_tokens_processed,
            "generated_tokens": generated_tokens,
            "tokens_per_step": self.total_tokens_processed / max(self.time, 1),
            "avg_latency": statistics.mean(latencies) if latencies else 0.0,
            "p95_latency": percentile(latencies, 0.95),
        }