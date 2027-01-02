"""Concurrent mask sessions across Python threads (parsanol-py#205).

Each worker thread opens its own `MaskSession` and steps a deep nested
JSON prefix (a whole-prefix step that spends milliseconds in the engine,
so the binding's Python and GIL cost is negligible). On the compiled
binding the step releases the GIL around the engine work, so workers scale
with the core count; a build that holds the GIL across the step stays at
one worker's throughput.

    python3 benchmarks/pyo3_mask_threads.py
    python3 benchmarks/pyo3_mask_threads.py --vocab-size 32768 --depth 6000 --steps 20
"""

from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
from pathlib import Path

import parsanol
from parsanol import _ffi
from parsanol._ffi import mask_free, mask_open, mask_step

DOC_ARTIFACT = Path(__file__).resolve().parents[1] / "tests/fixtures/constrain_json.json"


def build_vocab(size: int) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    fillers = [f"zz{index:06d}" for index in range(size - 256)]
    return [(index, text) for index, text in enumerate(chars + fillers)]


def run_workers(artifact: str, vocab: list[tuple[int, str]], prefixes: list[str],
                workers: int, passes: int) -> list[float]:
    rates: list[float] = []
    sessions = [mask_open(artifact, "main", vocab) for _ in range(workers)]
    for handle in sessions:
        mask_step(handle, prefixes[0])
    try:
        for _ in range(passes):
            barrier = threading.Barrier(workers + 1)
            errors: list[BaseException] = []

            def worker(index: int) -> None:
                handle = sessions[index]
                try:
                    barrier.wait()
                    for step in range(len(prefixes)):
                        mask_step(handle, prefixes[(step + index) % len(prefixes)])
                except BaseException as error:  # pragma: no cover - failure reporting
                    errors.append(error)

            threads = [
                threading.Thread(target=worker, args=(index,))
                for index in range(workers)
            ]
            for thread in threads:
                thread.start()
            barrier.wait()
            started = time.perf_counter()
            for thread in threads:
                thread.join()
            elapsed = time.perf_counter() - started
            if errors:
                raise errors[0]
            rates.append(workers * len(prefixes) / elapsed)
    finally:
        for handle in sessions:
            mask_free(handle)
    return rates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default=str(DOC_ARTIFACT))
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--depth", type=int, default=6000)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--workers", default="1,2,4")
    args = parser.parse_args()
    if _ffi._native is None:
        raise SystemExit("the compiled binding is not built in this install")
    artifact = Path(args.artifact).read_text(encoding="utf-8")
    vocab = build_vocab(args.vocab_size)
    prefixes = ["[" * (args.depth + (step % 5)) for step in range(args.steps)]
    print(
        f"# vocab={args.vocab_size} depth={args.depth} steps={args.steps} "
        f"py={sys.version.split()[0]} engine={_ffi.engine_version()}",
        flush=True,
    )
    base_rate: float | None = None
    for workers in (int(value) for value in args.workers.split(",")):
        rates = run_workers(artifact, vocab, prefixes, workers, args.passes)
        rate = statistics.median(rates)
        if base_rate is None:
            base_rate = rate
        print(
            f"W={workers}: {rate:,.0f} masks/s median ({rate / base_rate:.2f}x of W=1); "
            f"passes={[round(value) for value in rates]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
