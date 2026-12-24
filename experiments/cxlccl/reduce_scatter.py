#!/usr/bin/env python3
"""Sweep staged ReduceScatter and AllGather traffic.

ReduceScatter is the reduction path: each rank owns a contiguous output shard
and reduces remote contributions after staging. This script compares its
contribution counts and HBM residency with the one-shot AllGather path. It is a
deterministic architectural-model sweep, not a hardware measurement.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def scenarios(base):
    variants = [
        ("allgather", "stage", "staged"),
        ("reducescatter", "stage", "staged"),
        ("reducescatter", "direct", "near_memory"),
    ]
    for ranks in [2, 3, 6]:
        for chunks in [4, 8, 16]:
            for workload, tiering, reduction in variants:
                label = "reducescatter-near" if reduction == "near_memory" else workload
                yield (f"{label}-r{ranks}-c{chunks}",
                       dict(base, workload=workload, ranks=ranks, devices=6,
                            chunk_count=chunks, tiering=tiering,
                            reduction=reduction, policy="bounded_eager"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results" / "reducescatter")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    targets = [args.output / name for name in
               ["results.jsonl", "summary.csv", "provenance.json"]]
    if any(path.exists() for path in targets):
        raise SystemExit("Output already exists; choose a new --output directory")
    provenance = {
        "mgpusim_head": command("git", "rev-parse", "HEAD"),
        "working_tree": command("git", "status", "--short"),
        "go": command("go", "version"),
        "python": platform.python_version(),
        "command": "python3 experiments/cxlccl/reduce_scatter.py",
        "source_sha256": {},
    }
    for folder in ["amd/benchmarks/cxlccl", "amd/timing/cxlccl/research",
                   "amd/samples/cxlccl"]:
        for path in sorted((ROOT / folder).glob("*.go")):
            provenance["source_sha256"][str(path.relative_to(ROOT))] = \
                hashlib.sha256(path.read_bytes()).hexdigest()
    provenance["source_sha256"]["experiments/cxlccl/reduce_scatter.py"] = \
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    with tempfile.TemporaryDirectory(prefix="cxl-ccl-reduce-") as temp:
        binary = str(Path(temp) / "cxlccl")
        subprocess.run(["go", "build", "-mod=readonly", "-o", binary,
                        "./amd/samples/cxlccl"], cwd=ROOT, check=True)
        base = json.loads(command(binary, "-defaults"))
        base.update(workload="allgather", message_bytes=65536, functional=True,
                    iterations=1, staging_slots=4, staging_bytes=65536)
        with targets[0].open("x") as raw:
            for scenario, config in scenarios(base):
                path = Path(temp) / "config.json"
                path.write_text(json.dumps(config))
                result = json.loads(command(binary, "-config", str(path)))
                raw.write(json.dumps({"scenario": scenario, **result}) + "\n")
                iteration = result["iterations"][0]
                ranks = iteration["ranks"]
                peak = result["peak"]
                row = {
                    "scenario": scenario,
                    "workload": config["workload"],
                    "reduction": config["reduction"],
                    "tiering": config["tiering"],
                    "ranks": config["ranks"],
                    "chunks": config["chunk_count"],
                    "end_to_end_ns": iteration["end_to_end_ns"],
                    "collective_ns": iteration["collective_ns"],
                    "peak_time_ns": peak["peak_time_ns"],
                    "compute_bound_ns": peak["compute_bound_ns"],
                    "comm_bound_ns": peak["comm_bound_ns"],
                    "peak_bottleneck": peak["bottleneck"],
                    "peak_throughput_gbps": peak["peak_throughput_gbps"],
                    "peak_efficiency": iteration["peak_efficiency"],
                    "payload_verified": iteration["payload_verified"],
                    "remote_chunks": sum(r["remote_chunks"] for r in ranks),
                    "reduced_chunks": sum(r["reduced_chunks"] for r in ranks),
                    "reduction_contributions": sum(r["reduction_contributions"] for r in ranks),
                    "near_memory_contributions": sum(r["near_memory_contributions"] for r in ranks),
                    "peak_hbm_bytes": max(r["peak_hbm_bytes"] for r in ranks),
                    "mean_hbm_bytes": sum(r["mean_hbm_bytes"] for r in ranks) / len(ranks),
                }
                rows.append(row)
    with targets[1].open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[2].write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")
    for row in rows:
        print(f"{row['scenario']:22s} e2e={row['end_to_end_ns']:10.3f} "
              f"remote={row['remote_chunks']:3d} reduced={row['reduced_chunks']:3d} "
              f"contrib={row['reduction_contributions']:3d} "
              f"hbm={row['peak_hbm_bytes']:6d}")


if __name__ == "__main__":
    main()
