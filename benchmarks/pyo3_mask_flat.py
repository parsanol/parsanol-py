"""The incremental mask stepper: per-step cost flat in the prefix length (rs#1168).

`mask_advance(handle, token)` appends the chosen token to the session's own
prefix and returns the mask at the extended prefix — the same wire as
`mask_step(handle, previous_prefix + token)` — touching only the token per
step. This bench drives a 4,000-byte JSON string one single-byte token at a
time and reports the per-step wall time by prefix-length quartile for both
APIs: the advance path must be flat, the whole-prefix path grows with the
prefix (the caller rebuilds the prefix string and the step re-reads it every
time).

    python3 benchmarks/pyo3_mask_flat.py --vocab-size 32768 --steps 4000
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import parsanol
from parsanol import _ffi
from parsanol._ffi import mask_advance, mask_free, mask_open, mask_step


def build_vocab(size: int) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    fillers: list[str] = []
    while len(chars) + len(fillers) < size:
        fillers.append(f"zz{len(fillers):06d}")
    return [(i, tok) for i, tok in enumerate(chars + fillers)]


def doc_tokens(steps: int) -> list[str]:
    """A valid JSON document of exactly `steps` single-byte tokens: a JSON
    string of `steps - 2` `a` characters (one token per step, the last step
    closing the string)."""
    body = max(0, steps - 2)
    return ['"'] + ["a"] * body + ['"']


def med(ns: list[int]) -> float:
    return statistics.median(ns) / 1e3 if ns else float("nan")


def quartiles(ns: list[int]) -> list[dict]:
    """Per-step medians over the four prefix-length quartiles."""
    n = len(ns)
    q = n // 4 or 1
    out = []
    for i in range(4):
        lo = i * q
        hi = n if i == 3 else (i + 1) * q
        chunk = ns[lo:hi]
        out.append(
            {
                "prefix_from": lo,
                "prefix_to": hi,
                "median_us": med(chunk),
                "min_us": min(chunk) / 1e3 if chunk else float("nan"),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--artifact", default="tests/fixtures/constrain_json.json")
    ap.add_argument("--entry", default="main")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    with open(args.artifact, encoding="utf-8") as handle:
        artifact = handle.read()
    vocab = build_vocab(args.vocab_size)
    tokens = doc_tokens(args.steps)
    ctx = parsanol.NativeContext()
    assert _ffi._native is not None and _ffi._native_ready(), "compiled binding required"

    # A: the incremental advance path — only the token crosses per step.
    handle = mask_open(artifact, args.entry, vocab, context=ctx)
    advance_ns: list[int] = []
    advance_wires: list[bytes] = []
    try:
        for step, ch in enumerate(tokens):
            t0 = time.perf_counter_ns()
            out = mask_advance(handle, ch)
            advance_ns.append(time.perf_counter_ns() - t0)
            if step % 128 == 0:
                advance_wires.append(out)
            assert out and any(out), f"step {step}: the mask allows nothing"
    finally:
        mask_free(handle, context=ctx)

    # B: the whole-prefix path — the caller rebuilds the prefix and the step
    # re-reads/re-scans it every call.
    handle = mask_open(artifact, args.entry, vocab, context=ctx)
    whole_ns: list[int] = []
    prefix = ""
    try:
        for step, ch in enumerate(tokens):
            prefix += ch
            t0 = time.perf_counter_ns()
            out = mask_step(handle, prefix, context=ctx)
            whole_ns.append(time.perf_counter_ns() - t0)
            assert out and any(out), f"step {step}: the mask allows nothing"
    finally:
        mask_free(handle, context=ctx)

    # C: wire identity — the advance wire at every sampled step equals the
    # whole-prefix wire of a fresh session at the same prefix.
    prefix = ""
    ref = mask_open(artifact, args.entry, vocab, context=ctx)
    adv = mask_open(artifact, args.entry, vocab, context=ctx)
    checked = 0
    try:
        for step, ch in enumerate(tokens):
            prefix += ch
            out = mask_advance(adv, ch)
            if step % 128 == 0:
                want = mask_step(ref, prefix, context=ctx)
                assert out == want, f"wire diverged at step {step} ({len(prefix)} bytes)"
                checked += 1
    finally:
        mask_free(ref, context=ctx)
        mask_free(adv, context=ctx)

    report = {
        "vocab_size": args.vocab_size,
        "steps": args.steps,
        "advance": {
            "overall_median_us": med(advance_ns),
            "overall_min_us": min(advance_ns) / 1e3,
            "quartiles": quartiles(advance_ns),
        },
        "whole_prefix": {
            "overall_median_us": med(whole_ns),
            "overall_min_us": min(whole_ns) / 1e3,
            "quartiles": quartiles(whole_ns),
        },
        "wire_check_steps": checked,
    }

    print(f"== mask per-step cost vs prefix length (vocab {args.vocab_size}, {args.steps} steps) ==")
    print("| prefix-length quartile | advance median µs | whole-prefix median µs |")
    print("|---|---:|---:|")
    for a, w in zip(report["advance"]["quartiles"], report["whole_prefix"]["quartiles"]):
        print(
            f"| {a['prefix_from']}–{a['prefix_to']} | {a['median_us']:.2f} | {w['median_us']:.2f} |"
        )
    print(
        f"overall: advance median {report['advance']['overall_median_us']:.2f} µs "
        f"(min {report['advance']['overall_min_us']:.2f}), whole-prefix median "
        f"{report['whole_prefix']['overall_median_us']:.2f} µs; wire identical at "
        f"{checked} sampled steps"
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"results -> {args.json_out}")


if __name__ == "__main__":
    main()
