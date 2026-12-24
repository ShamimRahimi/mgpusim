#!/usr/bin/env python3
"""Replay a recorded GPU access trace under cache/prefetch policy changes.

Record once with MGPUSim:
  go run ./amd/samples/vectoradd -width 64 -height 64 \
    -trace-mem -trace-mem-events \
    -trace-mem-events-output trace.jsonl \
    -trace-mem-output profile.json -trace-mem-chunks 8 -disable-rtm

Then replay the same ordered accesses under several policies. This is a
deterministic trace replay, not a timing-accurate cache simulation.
"""
import argparse
from collections import Counter, OrderedDict
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def load_events(path):
    events = []
    with path.open() as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            if "line" not in event:
                raise SystemExit("trace event is missing the line field")
            events.append(event)
    if not events:
        raise SystemExit("trace has no events")
    return events


def trace_stats(events, line_bytes):
    lines = Counter(event["line"] for event in events)
    last = {}
    gaps = []
    reads = writes = 0
    for index, event in enumerate(events):
        line = event["line"]
        if line in last:
            gaps.append(index - last[line] - 1)
        last[line] = index
        if event.get("write"):
            writes += 1
        else:
            reads += 1
    ordered = sorted(lines.values())
    return {
        "accesses": len(events),
        "reads": reads,
        "writes": writes,
        "unique_lines": len(lines),
        "line_bytes": line_bytes,
        "mean_reuse": len(events) / len(lines),
        "median_reuse": statistics.median(ordered),
        "max_reuse": max(ordered),
        "mean_reuse_gap": statistics.fmean(gaps) if gaps else 0,
        "max_reuse_gap": max(gaps) if gaps else 0,
        "reuse_histogram": {str(k): ordered.count(k) for k in sorted(set(ordered))},
    }


def simulate(events, capacity, policy, line_bytes, prefetch_distance, threshold):
    order = OrderedDict()
    prefetched = set()
    total_reuse = Counter(event["line"] for event in events)
    hits = misses = evictions = bytes_fetched = 0
    prefetch_issued = prefetch_useful = bypassed = 0

    def insert(line, is_prefetch):
        nonlocal evictions, bytes_fetched, prefetch_issued
        if capacity <= 0:
            return
        if line in order:
            order.move_to_end(line)
            return
        bytes_fetched += line_bytes
        if is_prefetch:
            prefetch_issued += 1
            prefetched.add(line)
        while len(order) >= capacity:
            evicted, _ = order.popitem(last=False)
            evictions += 1
            prefetched.discard(evicted)
        order[line] = None

    for event in events:
        line = event["line"]
        if policy == "cold-bypass" and total_reuse[line] < threshold:
            misses += 1
            bypassed += 1
            bytes_fetched += line_bytes
            continue
        if capacity > 0 and line in order:
            hits += 1
            if line in prefetched:
                prefetch_useful += 1
                prefetched.discard(line)
            order.move_to_end(line)
            continue
        misses += 1
        if policy == "none" or capacity <= 0:
            bytes_fetched += line_bytes
            continue
        insert(line, False)
        if policy == "prefetch-next":
            insert(line + prefetch_distance, True)
    return {
        "policy": policy,
        "capacity_lines": capacity,
        "accesses": len(events),
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / len(events) if events else 0,
        "evictions": evictions,
        "bytes_fetched": bytes_fetched,
        "prefetch_issued": prefetch_issued,
        "prefetch_useful": prefetch_useful,
        "prefetch_accuracy": prefetch_useful / prefetch_issued if prefetch_issued else 0,
        "bypassed": bypassed,
        "mean_reuse": len(events) / len(total_reuse),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results" / "trace-replay")
    parser.add_argument("--line-bytes", type=int, default=64)
    parser.add_argument("--capacities", default="16,64,256")
    parser.add_argument("--policies", default="none,lru,prefetch-next,cold-bypass")
    parser.add_argument("--prefetch-distance", type=int, default=1)
    parser.add_argument("--admission-threshold", type=int, default=2)
    parser.add_argument("--hit-latency-ns", type=float, default=100.0)
    parser.add_argument("--miss-latency-ns", type=float, default=658.0)
    parser.add_argument("--prefetch-latency-ns", type=float, default=100.0)
    parser.add_argument("--bandwidth-gbps", type=float, default=20.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    targets = [args.output / name for name in
               ["summary.csv", "stats.json", "provenance.json"]]
    if any(path.exists() for path in targets):
        raise SystemExit("Output already exists; choose a new --output directory")
    events = load_events(args.trace)
    capacities = [int(v) for v in args.capacities.split(",") if v.strip()]
    policies = [v.strip() for v in args.policies.split(",") if v.strip()]
    rows = []
    for policy in policies:
        caps = [0] if policy == "none" else capacities
        for capacity in caps:
            rows.append(simulate(events, capacity, policy, args.line_bytes,
                                 args.prefetch_distance, args.admission_threshold))
    stats = trace_stats(events, args.line_bytes)
    for row in rows:
        row["hit_latency_ns"] = args.hit_latency_ns
        row["miss_latency_ns"] = args.miss_latency_ns
        row["prefetch_latency_ns"] = args.prefetch_latency_ns
        row["bandwidth_gbps"] = args.bandwidth_gbps
        row["ideal_time_ns"] = (
            row["accesses"] * args.hit_latency_ns
            + stats["unique_lines"] * args.line_bytes / args.bandwidth_gbps
        )
        row["estimated_time_ns"] = (
            row["hits"] * args.hit_latency_ns
            + row["misses"] * args.miss_latency_ns
            + row["prefetch_issued"] * args.prefetch_latency_ns
            + row["bytes_fetched"] / args.bandwidth_gbps
        )
        row["peak_efficiency"] = (
            row["ideal_time_ns"] / row["estimated_time_ns"]
            if row["estimated_time_ns"] > 0 else 0
        )
    with targets[0].open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[1].write_text(json.dumps(stats, indent=2) + "\n")
    provenance = {
        "mgpusim_head": command("git", "rev-parse", "HEAD"),
        "working_tree": command("git", "status", "--short"),
        "python": platform.python_version(),
        "command": "python3 experiments/cxlccl/trace_replay.py " +
                   f"--trace {args.trace} --line-bytes {args.line_bytes} "
                   f"--capacities {args.capacities} --policies {args.policies} "
                   f"--hit-latency-ns {args.hit_latency_ns} "
                   f"--miss-latency-ns {args.miss_latency_ns} "
                   f"--prefetch-latency-ns {args.prefetch_latency_ns} "
                   f"--bandwidth-gbps {args.bandwidth_gbps}",
        "trace": str(args.trace),
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "policy_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    targets[2].write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")
    print(f"trace stats: accesses={stats['accesses']} lines={stats['unique_lines']} "
          f"mean_reuse={stats['mean_reuse']:.2f} mean_gap={stats['mean_reuse_gap']:.2f}")
    for row in rows:
        print(f"{row['policy']:14s} cap={row['capacity_lines']:4d} "
              f"hit={row['hit_rate']:.3f} evict={row['evictions']:4d} "
              f"pref={row['prefetch_issued']:4d}/{row['prefetch_useful']:4d} "
              f"bypass={row['bypassed']:4d} "
              f"time={row['estimated_time_ns']:9.1f}ns "
              f"eff={row['peak_efficiency']:.3f}")


if __name__ == "__main__":
    main()
