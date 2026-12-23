#!/usr/bin/env python3
"""Measure the theoretical peak-performance lower bound for CXL-CCL scenarios.

Peak is computed from configured bandwidths and byte/compute work under ideal
steady-state assumptions: perfect load balance, full read/write/compute overlap,
unlimited HBM, and no startup, access latency, Doorbell, or protocol overhead.
It is a hardware-limit roofline for comparing implementations, not a hardware
measurement of any policy.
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
    for workload, ranks_list in [("allgather", [2, 3, 6]),
                                 ("reducescatter", [2, 3, 6]),
                                 ("producer_consumer", [2])]:
        for ranks in ranks_list:
            for chunks in [4, 8, 16]:
                yield (f"{workload}-r{ranks}-c{chunks}", "workload",
                       dict(base, workload=workload, ranks=ranks,
                            chunk_count=chunks, devices=6))
    for bandwidth in [5e9, 10e9, 20e9, 40e9]:
        yield (f"allgather-r3-c8-bw{int(bandwidth/1e9)}G", "bandwidth",
               dict(base, workload="allgather", ranks=3, chunk_count=8,
                    compute_ns=0, read_bps=bandwidth, write_bps=bandwidth,
                    device_aggregate_bps=1.5*bandwidth))
    for reuse in [1, 4, 16, 64]:
        for compute in [0, 500, 5000]:
            yield (f"allgather-r3-c8-reuse{reuse}-compute{compute}", "compute",
                   dict(base, workload="allgather", ranks=3, chunk_count=8,
                        reuse_count=reuse, compute_ns=compute))


def row_for(scenario, group, config, peak):
    return {
        "scenario": scenario,
        "group": group,
        "workload": config["workload"],
        "ranks": config["ranks"],
        "devices": config["devices"],
        "chunks": config["chunk_count"],
        "message_bytes": config["message_bytes"],
        "compute_ns": config["compute_ns"],
        "reuse_count": config["reuse_count"],
        "read_bps": config["read_bps"],
        "write_bps": config["write_bps"],
        "device_aggregate_bps": config["device_aggregate_bps"],
        "switch_bps": config["switch_bps"],
        "gpu_read_bps": config["gpu_read_bps"],
        "gpu_write_bps": config["gpu_write_bps"],
        "peak_time_ns": peak["peak_time_ns"],
        "compute_bound_ns": peak["compute_bound_ns"],
        "comm_bound_ns": peak["comm_bound_ns"],
        "peak_bottleneck": peak["bottleneck"],
        "peak_throughput_gbps": peak["peak_throughput_gbps"],
        "total_read_bytes": peak["total_read_bytes"],
        "total_write_bytes": peak["total_write_bytes"],
        "max_rank_read_bytes": peak["max_rank_read_bytes"],
        "max_rank_write_bytes": peak["max_rank_write_bytes"],
        "switch_bound_ns": peak["switch_bound_ns"],
        "device_read_bound_ns": peak["device_read_bound_ns"],
        "device_write_bound_ns": peak["device_write_bound_ns"],
        "device_aggregate_bound_ns": peak["device_aggregate_bound_ns"],
        "gpu_read_bound_ns": peak["gpu_read_bound_ns"],
        "gpu_write_bound_ns": peak["gpu_write_bound_ns"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results" / "peak")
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
        "command": "python3 experiments/cxlccl/peak.py",
        "source_sha256": {},
    }
    for folder in ["amd/benchmarks/cxlccl", "amd/timing/cxlccl/research",
                   "amd/samples/cxlccl"]:
        for path in sorted((ROOT / folder).glob("*.go")):
            provenance["source_sha256"][str(path.relative_to(ROOT))] = \
                hashlib.sha256(path.read_bytes()).hexdigest()
    provenance["source_sha256"]["experiments/cxlccl/peak.py"] = \
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    with tempfile.TemporaryDirectory(prefix="cxl-ccl-peak-") as temp:
        binary = str(Path(temp) / "cxlccl")
        subprocess.run(["go", "build", "-mod=readonly", "-o", binary,
                        "./amd/samples/cxlccl"], cwd=ROOT, check=True)
        base = json.loads(command(binary, "-defaults"))
        base.update(message_bytes=65536, functional=False, iterations=1,
                    chunk_count=8, policy="eager", tiering="stage")
        for scenario, group, config in scenarios(base):
            config = dict(config, chunk_bytes=0)
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(config))
            result = json.loads(command(binary, "-config", str(path), "-peak"))
            rows.append(row_for(scenario, group, config, result["peak"]))
            with targets[0].open("a") as raw:
                raw.write(json.dumps({"scenario": scenario, "group": group, **result}) + "\n")
    with targets[1].open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[2].write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")
    for row in rows[:3]:
        print(f"{row['scenario']:24s} peak={row['peak_time_ns']:9.3f} ns "
              f"compute={row['compute_bound_ns']:9.3f} "
              f"comm={row['comm_bound_ns']:9.3f} "
              f"bottleneck={row['peak_bottleneck']}")


if __name__ == "__main__":
    main()
