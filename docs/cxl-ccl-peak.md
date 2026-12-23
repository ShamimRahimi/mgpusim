# CXL-CCL peak-performance lower bound

Status: architectural roofline, 2026-12-24. This is a **hardware-limit model**,
not a measurement of a policy or of CXL hardware.

## Why a peak baseline

New mechanisms (`direct`, `reuse`, `promote`, ReduceScatter, future prefetch or
sectoring policies) need a common upper bound. For every configuration we report:

- **`peak_time_ns`**: the minimum end-to-end time achievable under ideal
  assumptions with the configured hardware rates;
- **`peak_throughput_gbps`**: aggregate payload bytes read and written divided by
  the minimum time;
- **`peak_efficiency`**: `peak_time_ns / end_to_end_ns` for a measured run,
  between 0 and 1; higher is closer to the hardware limit;
- **`bottleneck`**: `compute`, `switch`, `device_aggregate`, `device_read`,
  `device_write`, `gpu_read`, or `gpu_write`.

The peak is computed by `research.ComputePeak(config)` and included as `peak` in
every JSON result and in the sweep CSV files.

## Assumptions

Peak assumes:

- configured device, GPU, switch, aggregate, and directional bandwidths;
- perfect load balance of bytes across devices and ranks;
- perfect overlap of reads, writes, and compute;
- unlimited HBM and staging capacity;
- no DMA startup, access latency, Doorbell flush, refresh, poll, protocol
  overhead, HBM eviction, or contention.

This is intentionally optimistic: no implementation can be faster than it.
It is useful for comparing how much headroom a mechanism recovers, not for
claiming a real hardware speedup.

## Formulas

For one configuration:

```text
compute_bound = max over ranks of:
  remote_contributions(rank) * reuse(rank) * compute_ns

comm_bound = max(
  switch_bound,
  device_read_bound,
  device_write_bound,
  device_aggregate_bound,
  gpu_read_bound,
  gpu_write_bound
)

peak_time = max(compute_bound, comm_bound)
```

Byte totals for the three workloads:

| Workload | Total writes | Total reads | Max rank read |
| --- | --- | --- | --- |
| AllGather | `ranks * message` | `ranks * (ranks - 1) * message` | `(ranks - 1) * message` |
| ReduceScatter | `ranks * message` | `(ranks - 1) * message` | `(ranks - 1) * largest_shard` |
| producer_consumer | `message` | `message` | `message` |

`reuse` is summed over the configured per-chunk reuse profile when supplied.
ReduceScatter uses the busiest rank's shard, because the slowest rank bounds
end-to-end time.

## Command

```sh
# One configuration, no simulation
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/allgather-baseline.json -peak

# Full peak matrix
python3 experiments/cxlccl/peak.py
```

`peak.py` writes `results.jsonl`, `summary.csv`, and `provenance.json` under
`experiments/cxlccl/results/peak/`. It covers:

- AllGather, ReduceScatter, and producer-consumer across 2/3/6 ranks and
  4/8/16 chunks;
- device bandwidth 5/10/20/40 GB/s with compute disabled;
- reuse 1/4/16/64 with compute 0/500/5000 ns.

## Example peak rows

Default rates: 20 GB/s directional device/GPU, 30 GB/s device aggregate,
80 GB/s switch, 64 KiB message, 1,000 ns compute, 6 devices, 8 chunks.

| Scenario | Peak time | Compute bound | Communication bound | Bottleneck |
| --- | ---: | ---: | ---: | --- |
| AllGather, 2 ranks | 8,000 ns | 8,000 ns | 3,276.8 ns | compute |
| AllGather, 3 ranks | 16,000 ns | 16,000 ns | 7,372.8 ns | compute |
| AllGather, 6 ranks | 40,000 ns | 40,000 ns | 29,491.2 ns | compute |
| ReduceScatter, 2 ranks | 4,000 ns | 4,000 ns | 3,276.8 ns | compute |
| ReduceScatter, 3 ranks | 6,000 ns | 6,000 ns | 4,096 ns | compute |
| ReduceScatter, 6 ranks | 10,000 ns | 10,000 ns | 9,011.2 ns | compute |
| producer_consumer, 2 ranks | 8,000 ns | 8,000 ns | 3,276.8 ns | compute |

With compute disabled, AllGather, 3 ranks, 8 chunks:

| Device bandwidth | Peak time | Bottleneck |
| ---: | ---: | --- |
| 5 GB/s | 13,107.2 ns | device_aggregate |
| 10 GB/s | 7,372.8 ns | switch |
| 20 GB/s | 7,372.8 ns | switch |
| 40 GB/s | 7,372.8 ns | switch |

With compute varying, AllGather, 3 ranks, 8 chunks, reuse 1:

| Compute per access | Peak time | Bottleneck |
| ---: | ---: | --- |
| 0 ns | 7,372.8 ns | switch |
| 500 ns | 8,000 ns | compute |
| 5,000 ns | 80,000 ns | compute |

With compute 0 and reuse 16, peak stays 7,372.8 ns (communication-bound);
with compute 500 ns it becomes 128,000 ns (compute-bound).

## Interpreting efficiency

For the default AllGather scenario, the staged baseline's end-to-end time is
19,768.534 ns while peak is 16,000 ns:

```text
peak_efficiency = 16,000 / 19,768.534 ≈ 0.809
```

The remaining ~19% is startup, access latency, Doorbell, and non-ideal overlap.
Any new mechanism should report both absolute time and efficiency against the
same peak; a faster policy can still be far from peak, and a policy that reduces
HBM without reducing time may have the same efficiency.

## Limits

- Peak ignores protocol and software overhead, so small messages can be far from
  peak even with an optimal implementation.
- Perfect load balance may not hold for a specific placement or rank mapping.
- Peak is not a hardware measurement and does not validate CXL device behavior.
- Different assumptions (e.g., real startup latency or HBM capacity) require a
  separate "achievable ideal" model; keep this roofline explicit.
