#!/usr/bin/env python3
"""Benchmark CXL-CCL across workloads, message sizes, chunk counts, and reuse.

Runs real model configurations for AllGather, ReduceScatter, and producer-consumer
with cold (reuse 1) and warm (reuse 16) chunks. AllGather and producer-consumer
compare the staged baseline with the oracle policy that never stages one-shot
chunks; ReduceScatter uses staged reduction only.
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
    for workload, ranks, devices in [("allgather", 3, 6),
                                     ("reducescatter", 3, 6),
                                     ("producer_consumer", 2, 4)]:
        tiers = ["stage"] if workload == "reducescatter" else ["stage", "oracle"]
        for message in [4096, 65536, 1048576]:
            for chunks in [4, 8, 16]:
                chunk_bytes = (message + chunks - 1) // chunks
                for reuse in [1, 16]:
                    for tiering in tiers:
                        name = (f"{workload}-m{message}-c{chunks}"
                                f"-reuse{reuse}-{tiering}")
                        yield name, dict(
                            base, workload=workload, ranks=ranks,
                            devices=devices, message_bytes=message,
                            chunk_count=chunks, chunk_bytes=0,
                            reuse_count=reuse, tiering=tiering,
                            policy="bounded_eager",
                            staging_slots=4,
                            staging_bytes=4 * chunk_bytes,
                            hbm_bytes=2 * message,
                            functional=True, iterations=1)


def row_for(scenario, config, result):
    iteration = result["iterations"][0]
    peak = result["peak"]
    ranks = iteration["ranks"]
    return {
        "scenario": scenario,
        "workload": config["workload"],
        "ranks": config["ranks"],
        "devices": config["devices"],
        "message_bytes": config["message_bytes"],
        "chunk_count": config["chunk_count"],
        "reuse_count": config["reuse_count"],
        "tiering": config["tiering"],
        "end_to_end_ns": iteration["end_to_end_ns"],
        "collective_ns": iteration["collective_ns"],
        "peak_time_ns": peak["peak_time_ns"],
        "compute_bound_ns": peak["compute_bound_ns"],
        "comm_bound_ns": peak["comm_bound_ns"],
        "peak_bottleneck": peak["bottleneck"],
        "peak_throughput_gbps": peak["peak_throughput_gbps"],
        "peak_efficiency": iteration["peak_efficiency"],
        "payload_verified": iteration["payload_verified"],
        "remote_chunks": sum(rank["remote_chunks"] for rank in ranks),
        "direct_chunks": sum(rank["direct_chunks"] for rank in ranks),
        "staged_chunks": sum(rank["staged_chunks"] for rank in ranks),
        "reduced_chunks": sum(rank["reduced_chunks"] for rank in ranks),
        "reduction_contributions": sum(rank["reduction_contributions"] for rank in ranks),
        "peak_hbm_bytes": max(rank["peak_hbm_bytes"] for rank in ranks),
        "mean_hbm_bytes": sum(rank["mean_hbm_bytes"] for rank in ranks) / len(ranks),
        "data_stall_ns": sum(rank["data_stall_ns"] for rank in ranks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results" / "workload-matrix")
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
        "command": "python3 experiments/cxlccl/workload_matrix.py",
        "source_sha256": {},
    }
    for folder in ["amd/benchmarks/cxlccl", "amd/timing/cxlccl/research",
                   "amd/samples/cxlccl"]:
        for path in sorted((ROOT / folder).glob("*.go")):
            provenance["source_sha256"][str(path.relative_to(ROOT))] = \
                hashlib.sha256(path.read_bytes()).hexdigest()
    provenance["source_sha256"]["experiments/cxlccl/workload_matrix.py"] = \
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    with tempfile.TemporaryDirectory(prefix="cxl-ccl-workload-") as temp:
        binary = str(Path(temp) / "cxlccl")
        subprocess.run(["go", "build", "-mod=readonly", "-o", binary,
                        "./amd/samples/cxlccl"], cwd=ROOT, check=True)
        base = json.loads(command(binary, "-defaults"))
        base.update(functional=True, iterations=1, policy="bounded_eager")
        with targets[0].open("x") as raw:
            for scenario, config in scenarios(base):
                path = Path(temp) / "config.json"
                path.write_text(json.dumps(config))
                result = json.loads(command(binary, "-config", str(path)))
                raw.write(json.dumps({"scenario": scenario, **result}) + "\n")
                rows.append(row_for(scenario, config, result))
    with targets[1].open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[2].write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")
    for row in rows:
        if row["message_bytes"] == 65536 and row["chunk_count"] == 8 and row["reuse_count"] == 1:
            print(f"{row['scenario']:42s} e2e={row['end_to_end_ns']:10.3f} "
                  f"peak={row['peak_time_ns']:9.3f} "
                  f"direct={row['direct_chunks']:3d} staged={row['staged_chunks']:3d}")


if __name__ == "__main__":
    main()
