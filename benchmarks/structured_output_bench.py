"""Adapter overhead per step vs the raw ``mask_advance`` call (py#198).

Measures what each structured-output adapter adds per decoding step over
the engine's raw incremental advance (``parsanol_mask_advance_into``,
rs#1168), on the constrained-decoding cell's own inputs: the JSON artifact
(``tests/fixtures/constrain_json.json``, entry ``main``) and the
deterministic vocabulary of ``benchmarks/pyo3_mask_bench.py`` (256
single-byte tokens + json-inert fillers, 32k or 128k). The 28-step walk is
the mask's own greedy trajectory under that vocabulary (the lowest allowed
non-whitespace token each step -- ``-0.000...`` on the shipped JSON
artifact): every step's token is one the engine's mask admits, which the
adapters' ``accept_tokens`` requires. (The bare ``mask_step`` cell walks
the DOC's *prefixes* regardless of membership; the JSON fixture's oracle
does not admit the DOC's next byte at most prefixes, so a DOC walk cannot
drive an accepting backend.)

The per-step call shapes mirror the serving loops:

    raw           mask_advance(handle, token_text)
    vllm          grammar.fill_bitmask(bitmask, 0); grammar.accept_tokens("req", [tok])
    sglang        grammar.fill_vocab_mask(bitmask, 0); grammar.accept_token(tok)
    llguidance    interp.unsafe_compute_mask_ptr(ptr, nbytes); interp.commit_token(tok)

The bitmask row is a torch int32 tensor when torch is installed (the
serving stacks' own type) unless ``--bitmask pure`` asks for the pure
:class:`Bitmask`; a maskless run (``--bitmask none``) times the adapter
without any row write. Each session opens a fresh mask handle and walks
the whole trajectory; the per-step numbers are the calling thread's CPU
time (``time.thread_time_ns``) and wall time (``time.perf_counter_ns``)
across every step of every session.

    python3 benchmarks/structured_output_bench.py --vocab-size 32768 --sessions 6
"""

from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import time

import parsanol
from parsanol import _ffi
from parsanol._ffi import mask_advance, mask_free, mask_open, mask_step
from parsanol.contrib.structured_output import (
    Bitmask,
    ParsanolGrammarBackend,
    ParsanolInterpreter,
    ParsanolMaskSession,
    ParsanolStructuredOutputBackend,
    StructuredOutputOptions,
)

def build_vocab(size: int) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    fillers: list[str] = []
    while len(chars) + len(fillers) < size:
        fillers.append(f"zz{len(fillers):06d}")
    return [(i, token) for i, token in enumerate(chars + fillers)]


def allowed_trajectory(artifact: str, entry: str, vocab, vocab_size: int,
                       steps: int) -> list[tuple[int, str]]:
    """A greedy walk of tokens the engine mask allows at every step."""
    text_of = dict(vocab)
    words_per_row = (vocab_size + 31) // 32
    handle = mask_open(artifact, entry, vocab)
    picks: list[tuple[int, str]] = []
    prefix = ""
    try:
        for _ in range(steps):
            wire = mask_step(handle, prefix.encode("utf-8"))
            words = [int.from_bytes(wire[i:i + 4], "little")
                     for i in range(0, len(wire), 4)]
            allowed = []
            for word_index, word in enumerate(words):
                while word:
                    lowest = word & -word
                    token_id = word_index * 32 + lowest.bit_length() - 1
                    if token_id < vocab_size:
                        allowed.append(token_id)
                    word ^= lowest
            allowed.sort()
            if not allowed:
                raise SystemExit(f"the mask drained after {len(picks)} steps")
            non_ws = [token_id for token_id in allowed
                      if token_id not in (9, 10, 13, 32)]
            token_id = (non_ws or allowed)[0]
            text = text_of[token_id]
            picks.append((token_id, text))
            prefix += text
    finally:
        mask_free(handle)
    assert len(picks) == steps and words_per_row >= 1
    return picks


def _torch():
    try:
        import torch
    except Exception:
        return None
    return torch


def make_bitmask(kind: str, vocab_size: int):
    """(bitmask, reader) where reader(row=0) -> list of allowed token ids."""
    if kind == "none":
        return None, None
    if kind == "pure":
        bitmask = Bitmask.allocate(1, vocab_size)
        return bitmask, lambda row=0: [i for i in range(vocab_size)
                                       if bitmask.is_allowed(row, i)]
    torch = _torch()
    if torch is None:
        if kind == "torch":
            raise SystemExit("torch is not installed; --bitmask pure or none")
        bitmask = Bitmask.allocate(1, vocab_size)
        return bitmask, lambda row=0: [i for i in range(vocab_size)
                                       if bitmask.is_allowed(row, i)]
    words = (vocab_size + 31) // 32
    bitmask = torch.full((1, words), -1, dtype=torch.int32)

    def read(row: int = 0) -> list[int]:
        values = bitmask[row].tolist()
        allowed = []
        for word_index, word in enumerate(values):
            word &= 0xFFFFFFFF
            while word:
                lowest = word & -word
                token_id = word_index * 32 + lowest.bit_length() - 1
                if token_id < vocab_size:
                    allowed.append(token_id)
                word ^= lowest
        return sorted(allowed)

    return bitmask, read


class Clock:
    def __init__(self):
        self.wall: list[float] = []
        self.cpu: list[float] = []

    def measure(self, start_wall: int, start_cpu: int) -> None:
        self.cpu.append((time.thread_time_ns() - start_cpu) / 1e3)
        self.wall.append((time.perf_counter_ns() - start_wall) / 1e3)


def run_raw(artifact: str, entry: str, vocab, walk) -> Clock:
    clock = Clock()
    handle = mask_open(artifact, entry, vocab)
    try:
        mask_step(handle, b"")
        for _token_id, text in walk:
            start_wall = time.perf_counter_ns()
            start_cpu = time.thread_time_ns()
            mask_advance(handle, text)
            clock.measure(start_wall, start_cpu)
    finally:
        mask_free(handle)
    return clock


def run_vllm(artifact: str, entry: str, vocab, vocab_size: int, walk,
             bitmask_kind: str) -> tuple[Clock, Clock]:
    clock = Clock()
    fill_clock = Clock()
    backend = ParsanolStructuredOutputBackend(vocab=vocab, vocab_size=vocab_size)
    grammar = backend.compile_grammar(StructuredOutputOptions.GRAMMAR, artifact)
    bitmask, _reader = make_bitmask(bitmask_kind, vocab_size)
    try:
        for token_id, _text in walk:
            start_wall = time.perf_counter_ns()
            start_cpu = time.thread_time_ns()
            if bitmask is not None:
                grammar.fill_bitmask(bitmask, 0)
            after_fill_wall = time.perf_counter_ns()
            after_fill_cpu = time.thread_time_ns()
            grammar.accept_tokens("req", [token_id])
            clock.measure(start_wall, start_cpu)
            fill_clock.wall.append((after_fill_wall - start_wall) / 1e3)
            fill_clock.cpu.append((after_fill_cpu - start_cpu) / 1e3)
    finally:
        grammar.close()
        backend.destroy()
    return clock, fill_clock


def run_sglang(artifact: str, entry: str, vocab, vocab_size: int, walk,
               bitmask_kind: str) -> tuple[Clock, Clock]:
    clock = Clock()
    fill_clock = Clock()
    backend = ParsanolGrammarBackend(vocab=vocab, vocab_size=vocab_size)
    grammar = backend.dispatch_ebnf(artifact)
    bitmask, _reader = make_bitmask(bitmask_kind, vocab_size)
    try:
        for token_id, _text in walk:
            start_wall = time.perf_counter_ns()
            start_cpu = time.thread_time_ns()
            if bitmask is not None:
                grammar.fill_vocab_mask(bitmask, 0)
            after_fill_wall = time.perf_counter_ns()
            after_fill_cpu = time.thread_time_ns()
            grammar.accept_token(token_id)
            clock.measure(start_wall, start_cpu)
            fill_clock.wall.append((after_fill_wall - start_wall) / 1e3)
            fill_clock.cpu.append((after_fill_cpu - start_cpu) / 1e3)
    finally:
        grammar.close()
        backend.reset()
    return clock, fill_clock


def run_llguidance(artifact: str, entry: str, vocab, vocab_size: int, walk,
                   bitmask_kind: str) -> tuple[Clock, Clock]:
    clock = Clock()
    fill_clock = Clock()
    interp = ParsanolInterpreter(vocab, artifact)
    row_bytes = ((vocab_size + 31) // 32) * 4
    buffer = ctypes.create_string_buffer(row_bytes)
    address = ctypes.addressof(buffer)
    try:
        for token_id, _text in walk:
            start_wall = time.perf_counter_ns()
            start_cpu = time.thread_time_ns()
            if bitmask_kind != "none":
                interp.unsafe_compute_mask_ptr(address, row_bytes)
            after_fill_wall = time.perf_counter_ns()
            after_fill_cpu = time.thread_time_ns()
            interp.commit_token(token_id)
            clock.measure(start_wall, start_cpu)
            fill_clock.wall.append((after_fill_wall - start_wall) / 1e3)
            fill_clock.cpu.append((after_fill_cpu - start_cpu) / 1e3)
    finally:
        interp.close()
    return clock, fill_clock


def _allowed_from_wire(wire: bytes, vocab, vocab_size: int) -> list[int]:
    words = [int.from_bytes(wire[i:i + 4], "little")
             for i in range(0, len(wire), 4)]
    return [token_id for token_id, _ in vocab
            if token_id // 32 < len(words)
            and (words[token_id // 32] >> (token_id % 32)) & 1]


def verify_adapters(artifact: str, entry: str, vocab, vocab_size: int,
                    walk) -> None:
    """Untimed lockstep walk: each adapter's mask equals ``mask_step`` and
    every trajectory token is allowed by it."""
    row_bytes = ((vocab_size + 31) // 32) * 4

    def check(label, fill, accept):
        handle = mask_open(artifact, entry, vocab)
        bitmask = Bitmask.allocate(1, vocab_size)
        buffer = ctypes.create_string_buffer(row_bytes)
        prefix_text = ""
        try:
            for token_id, text in walk:
                expected = _allowed_from_wire(
                    mask_step(handle, prefix_text.encode("utf-8")), vocab, vocab_size)
                got = fill(bitmask, buffer)
                if got != expected:
                    raise SystemExit(
                        f"{label}: mask diverges at prefix {prefix_text!r}: "
                        f"{got} != {expected}")
                if token_id not in expected:
                    raise SystemExit(
                        f"{label}: token {token_id} not allowed at {prefix_text!r}")
                accept(token_id)
                prefix_text += text
        finally:
            mask_free(handle)

    def bitmask_allowed(bitmask, _buffer):
        return [i for i in range(vocab_size) if bitmask.is_allowed(0, i)]

    backend = ParsanolStructuredOutputBackend(vocab=vocab, vocab_size=vocab_size)
    grammar = backend.compile_grammar(StructuredOutputOptions.GRAMMAR, artifact)
    try:
        check("vllm",
              lambda bitmask, buffer: (grammar.fill_bitmask(bitmask, 0),
                                       bitmask_allowed(bitmask, buffer))[1],
              lambda token_id: grammar.accept_tokens("req", [token_id]))
    finally:
        grammar.close()
        backend.destroy()
    backend = ParsanolGrammarBackend(vocab=vocab, vocab_size=vocab_size)
    grammar = backend.dispatch_ebnf(artifact)
    try:
        check("sglang",
              lambda bitmask, buffer: (grammar.fill_vocab_mask(bitmask, 0),
                                       bitmask_allowed(bitmask, buffer))[1],
              grammar.accept_token)
    finally:
        grammar.close()
        backend.reset()
    interp = ParsanolInterpreter(vocab, artifact)
    try:
        def llg_fill(bitmask, buffer):
            interp.unsafe_compute_mask_ptr(ctypes.addressof(buffer), row_bytes)
            return _allowed_from_wire(buffer.raw, vocab, vocab_size)

        check("llguidance", llg_fill, interp.commit_token)
    finally:
        interp.close()


def summarize(clock: Clock) -> dict:
    return {
        "n": len(clock.cpu),
        "cpu_min": min(clock.cpu),
        "cpu_median": statistics.median(clock.cpu),
        "wall_min": min(clock.wall),
        "wall_median": statistics.median(clock.wall),
    }


def measure_accepting_probe(artifact: str, entry: str, vocab, vocab_size: int,
                            walk) -> tuple[float, float]:
    """(median, min) us of the accepting-state probe (a prefix parse) after
    each step -- what the stop-token policy costs per step when stop ids
    are configured."""
    session = ParsanolMaskSession(artifact, entry, vocab=vocab,
                                  vocab_size=vocab_size)
    samples = []
    try:
        for token_id, _text in walk:
            session.accept_tokens([token_id])
            start = time.thread_time_ns()
            session.is_accepting()
            samples.append((time.thread_time_ns() - start) / 1e3)
    finally:
        session.close()
    return statistics.median(samples), min(samples)


def _lowering_costs(artifact: str) -> dict:
    from parsanol.contrib.structured_output import lower_grammar, lower_regex

    out = {}
    for label, fn in (
        ("regex [0-9]+", lambda: lower_regex("[0-9]+")),
        ("lark start: \"a\" (\"b\" | \"c\")+", lambda: lower_grammar('start: "a" ("b" | "c")+')),
        ("artifact passthrough", lambda: lower_grammar(artifact)),
    ):
        samples = []
        for _ in range(20):
            start = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - start) / 1e3)
        out[label] = statistics.median(samples)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="tests/fixtures/constrain_json.json")
    parser.add_argument("--entry", default="main")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--sessions", type=int, default=6)
    parser.add_argument("--bitmask", choices=["auto", "torch", "pure", "none"],
                        default="auto")
    parser.add_argument("--modes", default="raw,vllm,sglang,llguidance")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    if _ffi._native is None:
        raise SystemExit("the compiled binding is not built in this install")
    artifact = open(args.artifact, encoding="utf-8").read()
    vocab = build_vocab(args.vocab_size)
    steps = args.steps
    bitmask_kind = args.bitmask
    if bitmask_kind == "auto":
        bitmask_kind = "torch" if _torch() is not None else "pure"
    walk = allowed_trajectory(artifact, args.entry, vocab, args.vocab_size, steps)
    if not args.no_verify:
        verify_adapters(artifact, args.entry, vocab, args.vocab_size, walk)
    modes = args.modes.split(",")
    load_start = os.getloadavg()
    print(f"# parsanol {parsanol.engine_version()} engine, vocab={args.vocab_size} "
          f"steps={steps} sessions={args.sessions} bitmask={bitmask_kind} "
          f"native={_ffi._native is not None}", flush=True)
    lowering = _lowering_costs(artifact)
    for label, microseconds in lowering.items():
        print(f"lowering: {label}: median {microseconds:.1f} us", flush=True)
    # session-open (mask_open + first step) cost
    opens = []
    for _ in range(3):
        start = time.thread_time_ns()
        session = ParsanolMaskSession(
            artifact, args.entry, vocab=vocab, vocab_size=args.vocab_size)
        session.close()
        opens.append((time.thread_time_ns() - start) / 1e3)
    print(f"session open (mask_open + first step): median {statistics.median(opens) / 1e3:.2f} ms",
          flush=True)
    probe_median, probe_min = measure_accepting_probe(
        artifact, args.entry, vocab, args.vocab_size, walk)
    print(f"accepting probe (prefix parse, stop-id policy): median {probe_median:.2f} us "
          f"min {probe_min:.2f} us", flush=True)
    runners = {
        "raw": lambda: (run_raw(artifact, args.entry, vocab, walk), None),
        "vllm": lambda: run_vllm(artifact, args.entry, vocab, args.vocab_size,
                                 walk, bitmask_kind),
        "sglang": lambda: run_sglang(artifact, args.entry, vocab, args.vocab_size,
                                     walk, bitmask_kind),
        "llguidance": lambda: run_llguidance(artifact, args.entry, vocab,
                                             args.vocab_size, walk, bitmask_kind),
    }
    # sessions interleave across modes, so every mode sees the same host load
    clocks = {mode: Clock() for mode in modes}
    fill_clocks = {mode: Clock() for mode in modes}
    per_session = {mode: [] for mode in modes}
    for _ in range(args.sessions):
        for mode in modes:
            session_clock, session_fill = runners[mode]()
            per_session[mode].append(statistics.median(session_clock.cpu))
            clocks[mode].cpu.extend(session_clock.cpu)
            clocks[mode].wall.extend(session_clock.wall)
            if session_fill is not None:
                fill_clocks[mode].cpu.extend(session_fill.cpu)
                fill_clocks[mode].wall.extend(session_fill.wall)
    for mode in modes:
        clock = clocks[mode]
        fill_clock = fill_clocks[mode]
        summary = summarize(clock)
        extra = ""
        if fill_clock.cpu:
            fill = summarize(fill_clock)
            extra = (f" fill_only_min={fill['cpu_min']:.2f}"
                     f" fill_only_median={fill['cpu_median']:.2f}"
                     f" accept_leg_median={summary['cpu_median'] - fill['cpu_median']:.2f}")
        print(
            f"{mode:11s} cpu_min={summary['cpu_min']:.2f} "
            f"cpu_median={summary['cpu_median']:.2f} "
            f"wall_min={summary['wall_min']:.2f} "
            f"wall_median={summary['wall_median']:.2f} (us/step){extra} "
            f"session_medians={[round(v, 2) for v in per_session[mode]]}",
            flush=True)
    print(f"load average start {load_start} end {os.getloadavg()}", flush=True)


if __name__ == "__main__":
    main()
