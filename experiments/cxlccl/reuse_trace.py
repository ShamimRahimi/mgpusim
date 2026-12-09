#!/usr/bin/env python3
"""Extract per-chunk reuse counts from real Accel-Sim GPU traces.

The repo ships NVIDIA/Accel-Sim `.traceg` files under `nvidia/trace/testdata`.
This tool counts global-memory accesses per 64-byte line, bins the lines into a
requested number of logical chunks, and reports the average reuse of each chunk.
The result is a JSON reuse profile for the CXL-CCL tiering model.

This is trace reuse, not a CXL hardware measurement. Trace addresses are global
GPU addresses from the recorded NVIDIA kernel; the binning is an approximation
of contiguous CXL message chunks.
"""
import argparse
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
ADDRESS = re.compile(r"0x([0-9a-fA-F]{8,})")
MEMORY_OP = re.compile(r"\b(?:LDG|STG|LD|ST|LDS|STS|ATOM|RED)\b")


def trace_files(path):
    if path.is_file():
        return [path]
    files = sorted(path.rglob("*.traceg"))
    if not files:
        raise SystemExit(f"no .traceg files under {path}")
    return files


def addresses(path):
    for line in path.read_text(errors="replace").splitlines():
        if not MEMORY_OP.search(line) or not line[:4].strip():
            continue
        match = ADDRESS.search(line)
        if match:
            yield int(match.group(1), 16)


def display(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def profile(trace_dir, chunks, line_bytes):
    files = trace_files(trace_dir)
    counts = {}
    total = 0
    for path in files:
        for address in addresses(path):
            line = address // line_bytes
            counts[line] = counts.get(line, 0) + 1
            total += 1
    if not counts:
        raise SystemExit(f"no memory addresses found in {trace_dir}")
    low, high = min(counts), max(counts)
    span = high - low + 1
    accesses = [0] * chunks
    lines = [0] * chunks
    for line, count in counts.items():
        bucket = min(chunks - 1, (line - low) * chunks // span)
        accesses[bucket] += count
        lines[bucket] += 1
    reuse = [max(1, round(accesses[i] / lines[i])) if lines[i] else 1
             for i in range(chunks)]
    all_reuse = sorted(counts.values())
    return {
        "source_trace": display(trace_dir),
        "trace_files": [display(path) for path in files],
        "chunks": chunks,
        "line_bytes": line_bytes,
        "accesses": total,
        "unique_lines": len(counts),
        "mean_reuse": total / len(counts),
        "median_reuse": statistics.median(all_reuse),
        "max_reuse": max(all_reuse),
        "reuse_counts": reuse,
        "chunk_accesses": accesses,
        "chunk_lines": lines,
        "histogram": {str(k): all_reuse.count(k) for k in sorted(set(all_reuse))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path,
                        default=ROOT / "nvidia/trace/testdata/vectoradd")
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--line-bytes", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.chunks < 1 or args.line_bytes < 1:
        raise SystemExit("chunks and line bytes must be positive")
    result = profile(args.trace_dir, args.chunks, args.line_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.output}: accesses={result['accesses']} "
          f"lines={result['unique_lines']} mean_reuse={result['mean_reuse']:.2f} "
          f"profile={result['reuse_counts']}")


if __name__ == "__main__":
    main()
