#!/usr/bin/env python3
"""VmSession: an edit's derivation + shape vs a fresh parse (parsanol-py#183).

The edit-aware bytecode-VM session (engine rs#1155) re-parses only the
region an edit touched; this script measures that on a large document:
one session is cold-parsed, then edits are applied with `parse_with_edit`
and every tree is checked against a fresh parse of the edited text.

The numbers are the Python call wall time and the session's own phase
counters (`stats()`): `last_derive_us` (engine derivation),
`last_shape_us` (incremental re-encode for the walker's key layout + the
engine's incremental Parslet transform through `NormalizeCache`, rs#1169)
and `last_build_us` (Python object build). The shape pass re-encodes and
re-normalizes only the containers whose raw identity changed; untouched
subtrees come from the caches (`normalize_hits` / `normalize_misses`).

Usage:
  python benchmarks/pyo3_vmsession_bench.py <grammar.json> <document.exp> [--rounds 3]
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import sys
import time
from pathlib import Path

from parsanol import VmSession, _ffi

INSERT = "-- middle edit comment\n"


def insert_comment(source: str, offset: int) -> str:
    return source[:offset] + INSERT + source[offset:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("grammar", type=Path, help="portable grammar JSON (grammar wire)")
    parser.add_argument("document", type=Path, help="the large document")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--edits", type=int, default=5)
    args = parser.parse_args()
    if _ffi._native is None or not hasattr(_ffi._native, "VmSession"):
        print("the compiled binding lacks VmSession", file=sys.stderr)
        return 2
    gc.disable()
    grammar = args.grammar.read_text(encoding="utf-8")
    source = args.document.read_text(encoding="utf-8")
    mid = len(source) // 2
    mid_line = source.rfind("\n", 0, mid) + 1
    edited = insert_comment(source, mid_line)
    print(f"python {sys.version.split()[0]} | document {len(source)} B | "
          f"edit: insert {len(INSERT)} B at offset {mid_line} | "
          f"load {[round(x, 1) for x in os.getloadavg()]}")

    t0 = time.perf_counter()
    probe = VmSession(grammar)
    open_ms = (time.perf_counter() - t0) * 1e3
    print(f"session open (grammar decode + bytecode compile): {open_ms:.0f} ms")
    probe.parse(source)
    cold = probe.stats()
    started = time.perf_counter()
    probe.parse(source)
    cold_wall = time.perf_counter() - started
    cold = probe.stats()
    print(f"cold parse: call {cold_wall * 1e3:.0f} ms = "
          f"derive {cold['last_derive_us'] / 1e3:.0f} ms + "
          f"shape {cold['last_shape_us'] / 1e3:.0f} ms + "
          f"build {cold['last_build_us'] / 1e3:.0f} ms | entries {cold['entries']} | "
          f"normalize {cold['normalize_hits']} hits / {cold['normalize_misses']} misses")
    probe.close()

    edit_totals = []
    edit_derive = []
    edit_shape = []
    edit_build = []
    edit_norm_hits = []
    edit_norm_misses = []
    fresh_totals = []
    fresh_derive = []
    fresh_shape = []
    fresh_build = []
    ratios = []
    for _ in range(args.rounds):
        session = VmSession(grammar)
        session.parse(source)
        started = time.perf_counter()
        edit_tree = session.parse_with_edit(edited, mid_line, 0, len(INSERT))
        edit_wall = time.perf_counter() - started
        stats = session.stats()
        assert stats["cold"] is False, "the edit fell back to a cold parse"
        session.close()
        fresh = VmSession(grammar)
        started = time.perf_counter()
        fresh_tree = fresh.parse(edited)
        fresh_wall = time.perf_counter() - started
        fresh_stats = fresh.stats()
        fresh.close()
        assert edit_tree == fresh_tree, "edit tree differs from a fresh VM parse"
        edit_totals.append(edit_wall)
        edit_derive.append(stats["last_derive_us"] / 1e3)
        edit_shape.append(stats["last_shape_us"] / 1e3)
        edit_build.append(stats["last_build_us"] / 1e3)
        edit_norm_hits.append(stats["normalize_hits"])
        edit_norm_misses.append(stats["normalize_misses"])
        fresh_totals.append(fresh_wall)
        fresh_derive.append(fresh_stats["last_derive_us"] / 1e3)
        fresh_shape.append(fresh_stats["last_shape_us"] / 1e3)
        fresh_build.append(fresh_stats["last_build_us"] / 1e3)
        ratios.append(fresh_wall / edit_wall)
    print(f"edit ({args.rounds} interleaved rounds, medians): "
          f"call {statistics.median(edit_totals) * 1e3:.0f} ms = "
          f"derive {statistics.median(edit_derive):.2f} ms + "
          f"shape {statistics.median(edit_shape):.1f} ms + "
          f"build {statistics.median(edit_build):.0f} ms | "
          f"normalize {statistics.median(edit_norm_hits):.0f} hits / "
          f"{statistics.median(edit_norm_misses):.0f} misses")
    print(f"fresh VmSession parse: call {statistics.median(fresh_totals) * 1e3:.0f} ms = "
          f"derive {statistics.median(fresh_derive):.0f} ms + "
          f"shape {statistics.median(fresh_shape):.0f} ms + "
          f"build {statistics.median(fresh_build):.0f} ms")
    print(f"edit vs fresh VM parse: derivation {statistics.median(fresh_derive) / statistics.median(edit_derive):.0f}x, "
          f"end-to-end {statistics.median(ratios):.2f}x")

    # an edit sequence on one session: every step equals a fresh parse
    session = VmSession(grammar)
    current = source
    session.parse(current)
    step_ms = []
    for step in range(args.edits):
        offset = len(current) // 3 + step * 17
        offset = current.find("\n", offset) + 1
        text = insert_comment(current, offset)
        started = time.perf_counter()
        tree = session.parse_with_edit(text, offset, 0, len(INSERT))
        step_ms.append((time.perf_counter() - started) * 1e3)
        fresh = VmSession(grammar)
        assert tree == fresh.parse(text), f"edit {step} diverged from a fresh parse"
        fresh.close()
        stats = session.stats()
        assert stats["cold"] is False and stats["hits"] > 0, (step, stats)
        current = text
    print(f"{args.edits}-edit sequence on one session: parity identical every step; "
          f"edit call median {statistics.median(step_ms):.0f} ms "
          f"(derive {stats['last_derive_us'] / 1e3:.2f} ms last, "
          f"shape {stats['last_shape_us'] / 1e3:.1f} ms last, "
          f"normalize {stats['normalize_hits']} hits / {stats['normalize_misses']} misses last), "
          f"entries {stats['entries']}, compactions {session.compactions}")
    session.close()

    # the public fresh parse path (PortableParser via parse_shaped)
    started = time.perf_counter()
    public = _ffi.parse_shaped(grammar, edited)
    public_s = time.perf_counter() - started
    print(f"fresh public parse_shaped(grammar, edited): {public_s:.2f} s | "
          f"parity {public == edit_tree}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
