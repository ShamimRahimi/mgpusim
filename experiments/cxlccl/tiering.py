#!/usr/bin/env python3
"""Compare stage, direct, reuse and promote CXL tiering policies.

This is a deterministic architectural-model sweep, not a hardware measurement.
It verifies that every policy produces the same payload digest as the staged
baseline and reports HBM residency, direct accesses and promotion behavior.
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
TIERS = ["stage", "direct", "reuse", "promote", "oracle"]


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def scenarios(base, profile):
    chunk_bytes = (base["message_bytes"] + base["chunk_count"] - 1) // base["chunk_count"]
    tight = chunk_bytes * base["staging_slots"]
    roomy = tight * 2
    for reuse in [1, 2, 4, 8]:
        for capacity, hbm_bytes in [("tight", tight), ("roomy", roomy)]:
            yield (f"reuse{reuse}-{capacity}",
                   dict(base, reuse_count=reuse, promotion_threshold=2,
                        hbm_bytes=hbm_bytes))
    if profile:
        name = Path(profile["source_trace"]).stem
        for capacity, hbm_bytes in [("tight", tight), ("roomy", roomy)]:
            yield (f"trace-{name}-{capacity}",
                   dict(base, reuse_count=1, reuse_counts=profile["reuse_counts"],
                        promotion_threshold=2, hbm_bytes=hbm_bytes))


def rows_for(scenario, config, result):
    config = result["config"]
    peak = result["peak"]
    for iteration in result["iterations"]:
        ranks = iteration["ranks"]
        row = {
            "scenario": scenario,
            "tiering": config["tiering"],
            "reuse_profile": "trace" if config.get("reuse_counts") else "scalar",
            "reuse_count": config["reuse_count"],
            "promotion_threshold": config["promotion_threshold"],
            "hbm_bytes": config["hbm_bytes"],
            "generation": iteration["generation"],
            "collective_ns": iteration["collective_ns"],
            "end_to_end_ns": iteration["end_to_end_ns"],
            "peak_time_ns": peak["peak_time_ns"],
            "compute_bound_ns": peak["compute_bound_ns"],
            "comm_bound_ns": peak["comm_bound_ns"],
            "peak_bottleneck": peak["bottleneck"],
            "peak_throughput_gbps": peak["peak_throughput_gbps"],
            "peak_efficiency": iteration["peak_efficiency"],
            "payload_verified": iteration["payload_verified"],
            "output_sha256": iteration.get("output_sha256", ""),
        }
        for metric in ["direct_chunks", "staged_chunks", "direct_accesses",
                       "staged_accesses", "promotions", "capacity_fallbacks"]:
            row[metric] = sum(rank[metric] for rank in ranks)
        row["data_stall_ns"] = sum(rank["data_stall_ns"] for rank in ranks)
        row["peak_hbm_bytes"] = max(rank["peak_hbm_bytes"] for rank in ranks)
        row["mean_hbm_bytes"] = sum(rank["mean_hbm_bytes"] for rank in ranks) / len(ranks)
        row["hbm_utilization"] = sum(rank["hbm_utilization"] for rank in ranks) / len(ranks)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results" / "tiering")
    parser.add_argument("--reuse-profile", type=Path,
                        help="JSON reuse profile from reuse_trace.py or -trace-mem")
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
        "command": "python3 experiments/cxlccl/tiering.py" +
                   (f" --reuse-profile {args.reuse_profile}" if args.reuse_profile else ""),
        "source_sha256": {},
    }
    for folder in ["amd/benchmarks/cxlccl", "amd/timing/cxlccl/research",
                   "amd/samples/cxlccl", "amd/samples/runner/memtrace"]:
        for path in sorted((ROOT / folder).glob("*.go")):
            provenance["source_sha256"][str(path.relative_to(ROOT))] = \
                hashlib.sha256(path.read_bytes()).hexdigest()
    for path in ["experiments/cxlccl/tiering.py", "experiments/cxlccl/reuse_trace.py"]:
        provenance["source_sha256"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()

    rows = []
    with tempfile.TemporaryDirectory(prefix="cxl-ccl-tiering-") as temp:
        binary = str(Path(temp) / "cxlccl")
        subprocess.run(["go", "build", "-mod=readonly", "-o", binary,
                        "./amd/samples/cxlccl"], cwd=ROOT, check=True)
        base = json.loads(command(binary, "-defaults"))
        base.update(policy="bounded_eager", workload="allgather", ranks=3,
                    devices=6, message_bytes=65536, chunk_count=8,
                    functional=True, iterations=1, staging_slots=4,
                    staging_bytes=65536)
        profile = None
        if args.reuse_profile:
            profile = json.loads(args.reuse_profile.read_text())
            if len(profile["reuse_counts"]) != base["chunk_count"]:
                raise SystemExit("reuse profile chunk count does not match the benchmark")
            provenance["reuse_profile"] = str(args.reuse_profile)
            provenance["source_sha256"][str(args.reuse_profile)] = \
                hashlib.sha256(args.reuse_profile.read_bytes()).hexdigest()
        with targets[0].open("x") as raw:
            for scenario, config in scenarios(base, profile):
                reference = None
                for tiering in TIERS:
                    actual = dict(config, tiering=tiering)
                    path = Path(temp) / "config.json"
                    path.write_text(json.dumps(actual))
                    result = json.loads(command(binary, "-config", str(path)))
                    digest = result["iterations"][0].get("output_sha256")
                    if tiering == "stage":
                        reference = digest
                    elif digest != reference:
                        raise RuntimeError(f"payload differs in {scenario}/{tiering}")
                    raw.write(json.dumps({"scenario": scenario, **result}) + "\n")
                    rows.extend(rows_for(scenario, actual, result))

    stage = {row["scenario"]: row for row in rows if row["tiering"] == "stage"}
    for row in rows:
        baseline = stage[row["scenario"]]
        row["time_vs_stage"] = row["end_to_end_ns"] / baseline["end_to_end_ns"]
        row["hbm_saved_vs_stage"] = baseline["peak_hbm_bytes"] - row["peak_hbm_bytes"]

    with targets[1].open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[2].write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")
    for row in rows:
        if row["generation"] == 0 and row["reuse_count"] == 1:
            print(f"{row['tiering']:8s} reuse=1 hbm={row['hbm_bytes']:6d} "
                  f"time={row['end_to_end_ns']:10.3f} ns "
                  f"peak_hbm={row['peak_hbm_bytes']:6d} "
                  f"direct={row['direct_chunks']:2d} staged={row['staged_chunks']:2d}")


if __name__ == "__main__":
    main()
