#!/usr/bin/env python3
"""Broad benchmark matrix across sizes, chunks, reuse, layouts, and HBM pressure.

Three groups:
  size:    message 4 KiB..256 KiB, chunks 1..32, reuse 1/4/16, tiering variants
  layout:  ranks 2/3/6, devices 6 (and producer-consumer devices 4/6)
  hbm:     0..8x message HBM budget, reuse 1/4/16, five tiering policies

Outputs summary.csv, results.jsonl, and provenance.json. This is the
architecture-level CXL model, not a hardware measurement.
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
VARIANTS = [
    ("allgather", "stage", "staged"),
    ("allgather", "oracle", "staged"),
    ("reducescatter", "stage", "staged"),
    ("reducescatter", "direct", "near_memory"),
    ("reducescatter", "oracle", "near_memory"),
    ("producer_consumer", "stage", "staged"),
    ("producer_consumer", "oracle", "staged"),
]


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def variant_name(workload, tiering, reduction):
    label = workload
    if reduction == "near_memory":
        label += "-near"
    return label, tiering, reduction


def scenarios(base):
    for message in [4096, 16384, 65536, 262144]:
        for chunks in [1, 4, 8, 16, 32]:
            chunk_bytes = (message + chunks - 1) // chunks
            for reuse in [1, 4, 16]:
                for workload, tiering, reduction in VARIANTS:
                    label, _, _ = variant_name(workload, tiering, reduction)
                    ranks, devices = (2, 4) if workload == "producer_consumer" else (3, 6)
                    yield (f"size-{label}-m{message}-c{chunks}-r{reuse}-{tiering}", "size",
                           dict(base, workload=workload, ranks=ranks, devices=devices,
                                message_bytes=message, chunk_count=chunks,
                                chunk_bytes=0, reuse_count=reuse, tiering=tiering,
                                reduction=reduction, policy="bounded_eager",
                                staging_slots=4, staging_bytes=4 * chunk_bytes,
                                hbm_bytes=2 * message, functional=True, iterations=1))
    for ranks in [2, 3, 6]:
        for chunks in [4, 8, 16]:
            for reuse in [1, 16]:
                for workload, tiering, reduction in VARIANTS:
                    if workload == "producer_consumer" and ranks != 2:
                        continue
                    if workload == "reducescatter" and reduction == "near_memory" and tiering == "stage":
                        continue
                    devices = 6
                    yield (f"layout-{workload}-r{ranks}-c{chunks}-reuse{reuse}-{tiering}", "layout",
                           dict(base, workload=workload, ranks=ranks, devices=devices,
                                message_bytes=65536, chunk_count=chunks, chunk_bytes=0,
                                reuse_count=reuse, tiering=tiering, reduction=reduction,
                                policy="bounded_eager", staging_slots=4,
                                staging_bytes=4 * ((65536 + chunks - 1) // chunks),
                                hbm_bytes=2 * 65536, functional=True, iterations=1))
    chunk_bytes = 65536 // 8
    for hbm_factor in [0, 0.25, 0.5, 1, 2, 8]:
        hbm_bytes = int(65536 * hbm_factor)
        for reuse in [1, 4, 16]:
            for workload, tiering in [("allgather", "stage"), ("allgather", "direct"),
                                      ("allgather", "reuse"), ("allgather", "promote"),
                                      ("allgather", "oracle"),
                                      ("reducescatter", "stage"),
                                      ("reducescatter", "direct"),
                                      ("reducescatter", "oracle")]:
                reduction = "near_memory" if workload == "reducescatter" and tiering != "stage" else "staged"
                yield (f"hbm-{workload}-h{hbm_factor}-reuse{reuse}-{tiering}", "hbm",
                       dict(base, workload=workload, ranks=3, devices=6,
                            message_bytes=65536, chunk_count=8, chunk_bytes=0,
                            reuse_count=reuse, tiering=tiering, reduction=reduction,
                            policy="bounded_eager", staging_slots=4,
                            staging_bytes=4 * chunk_bytes, hbm_bytes=hbm_bytes,
                            functional=True, iterations=1))


def row_for(scenario, group, config, result):
    iteration = result["iterations"][0]
    peak = result["peak"]
    ranks = iteration["ranks"]
    return {
        "scenario": scenario, "group": group,
        "workload": config["workload"], "tiering": config["tiering"],
        "reduction": config["reduction"], "ranks": config["ranks"],
        "devices": config["devices"], "message_bytes": config["message_bytes"],
        "chunk_count": config["chunk_count"], "reuse_count": config["reuse_count"],
        "hbm_bytes": config["hbm_bytes"],
        "end_to_end_ns": iteration["end_to_end_ns"],
        "collective_ns": iteration["collective_ns"],
        "peak_time_ns": peak["peak_time_ns"],
        "compute_bound_ns": peak["compute_bound_ns"],
        "comm_bound_ns": peak["comm_bound_ns"],
        "peak_bottleneck": peak["bottleneck"],
        "peak_efficiency": iteration["peak_efficiency"],
        "payload_verified": iteration["payload_verified"],
        "remote_chunks": sum(r["remote_chunks"] for r in ranks),
        "direct_chunks": sum(r["direct_chunks"] for r in ranks),
        "staged_chunks": sum(r["staged_chunks"] for r in ranks),
        "reduced_chunks": sum(r["reduced_chunks"] for r in ranks),
        "reduction_contributions": sum(r["reduction_contributions"] for r in ranks),
        "near_memory_contributions": sum(r["near_memory_contributions"] for r in ranks),
        "peak_hbm_bytes": max(r["peak_hbm_bytes"] for r in ranks),
        "mean_hbm_bytes": sum(r["mean_hbm_bytes"] for r in ranks) / len(ranks),
        "data_stall_ns": sum(r["data_stall_ns"] for r in ranks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results" / "broad-matrix")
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
        "command": "python3 experiments/cxlccl/broad_matrix.py",
        "source_sha256": {},
    }
    for folder in ["amd/benchmarks/cxlccl", "amd/timing/cxlccl/research",
                   "amd/samples/cxlccl"]:
        for path in sorted((ROOT / folder).glob("*.go")):
            provenance["source_sha256"][str(path.relative_to(ROOT))] = \
                hashlib.sha256(path.read_bytes()).hexdigest()
    provenance["source_sha256"]["experiments/cxlccl/broad_matrix.py"] = \
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    with tempfile.TemporaryDirectory(prefix="cxl-ccl-broad-") as temp:
        binary = str(Path(temp) / "cxlccl")
        subprocess.run(["go", "build", "-mod=readonly", "-o", binary,
                        "./amd/samples/cxlccl"], cwd=ROOT, check=True)
        base = json.loads(command(binary, "-defaults"))
        base.update(functional=True, iterations=1, policy="bounded_eager")
        with targets[0].open("x") as raw:
            for scenario, group, config in scenarios(base):
                path = Path(temp) / "config.json"
                path.write_text(json.dumps(config))
                result = json.loads(command(binary, "-config", str(path)))
                raw.write(json.dumps({"scenario": scenario, "group": group, **result}) + "\n")
                rows.append(row_for(scenario, group, config, result))
    with targets[1].open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    targets[2].write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.output}")
    for group in ["size", "layout", "hbm"]:
        subset = [r for r in rows if r["group"] == group]
        print(f"{group}: {len(subset)} rows, verified={sum(1 for r in subset if r['payload_verified'])}")


if __name__ == "__main__":
    main()
