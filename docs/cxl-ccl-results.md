# Initial CXL-CCL prefetch results

2026-11-20. These are predictions of the architecture model documented in
[cxl-ccl-model.md](cxl-ccl-model.md), using illustrative assumptions. They do not
establish real H100/CXL performance or reproduce the paper's measured curves.

## Artifacts and checks

The [validated CSV](../experiments/cxlccl/results/final/summary.csv),
[raw JSONL](../experiments/cxlccl/results/final/results.jsonl), and
[provenance](../experiments/cxlccl/results/final/provenance.json) contain 305
iteration records: 59 distinct parameter scenarios, five policies each, plus two
additional repeated iterations of the validation scenario. There are 275
functional records and 30 timing-only records (the six decimal-1-GB scenarios
under five policies). Every functional policy matched its eager reference's
canonical output checksum. The source hashes describe the uncommitted code at
the time of execution; these are deterministic scenarios, not independent random
samples. Repeated identical runs are not confidence intervals.

The scenarios include baseline validation, chunk counts 1/2/4/8/16/32, compute
0/500/5000 ns, HBM slots 1/2/4/8, ranks 2/3/6, devices 6/12, DMA channels 1/2,
switch budgets 10/80 GB/s, device directional rates 5/10/20/40 GB/s, delayed
producers, and a two-rank producer-consumer workload. The full configuration for
every row is in raw JSONL. Scalar sweep changes are not a full Cartesian search
of every modeling assumption.

Targeted CXL tests pass, including race-enabled tests; targeted lint reports
zero issues. Full-repository lint fails in unrelated DNN tests because ignored,
generated mock types are absent. No full-repository test or lint success is
claimed. The sibling Akita checkout remains untouched, and the three pre-existing
MGPUSim modifications remain intact.

## Mixed outcomes, not a universal speedup

The table counts generation-zero results across the 59 scenarios. A timing
difference smaller than 0.01% is classified as a tie. Speedup is baseline time
divided by policy time; below 1 means worse.

| Look-ahead | Faster / tied / slower versus eager | Speedup range versus eager | Faster / tied / slower versus bounded eager |
| --- | --- | --- | --- |
| 1 | 15 / 19 / 25 | 0.5862-1.0974 | 13 / 21 / 25 |
| 2 | 12 / 44 / 3 | 0.5862-1.0942 | 12 / 46 / 1 |
| 4 | 7 / 49 / 3 | 0.5862-1.0473 | 2 / 54 / 3 |

These counts are descriptive of the chosen matrix, not probabilities or a claim
that one distance is generally optimal. They include very different workloads.
The smaller worst-case ratio against eager is largely a buffer-budget effect;
the bounded eager comparison must accompany it.

### Default functional validation: no benefit from distance two

Three ranks, six devices, 65,536 bytes per producer, eight chunks, one DMA
channel per direction, 1,000 ns compute per remote chunk, 80 GB/s switch budget:

| Policy | Compute-inclusive completion (ns) | Sum of data stalls (ns) | Maximum HBM bytes per rank |
| --- | --- | --- | --- |
| Eager | 19,768.534 | 9,293.105 | 24,576 |
| Bounded eager | 19,768.534 | 9,293.105 | 24,576 |
| Look-ahead 1 | 20,871.821 | 11,398.812 | 16,384 |
| Look-ahead 2 | 19,768.534 | 9,293.105 | 24,576 |
| Look-ahead 4 | 19,768.534 | 9,293.105 | 24,576 |

Distance one reduces occupancy but worsens completion by about 5.58%. Distances
two and four merely reproduce the eager outcome. A larger hit count or a larger
distance does not itself demonstrate a speedup.

### Contention case 40: less compute-inclusive time, later communication completion

Three ranks, six devices, 65,536 bytes per producer, eight chunks, **two** DMA
channels per direction, 1,000 ns compute, 80 GB/s switch budget:

| Policy | Last receive (ns) | Compute-inclusive completion (ns) | Sum of data stalls (ns) | Maximum HBM bytes per rank |
| --- | --- | --- | --- | --- |
| Eager | 14,237.703 | 21,722.501 | 14,322.802 | 73,728 |
| Bounded eager | 18,732.101 | 21,722.501 | 14,322.802 | 32,768 |
| Look-ahead 1 | 18,794.601 | 19,794.601 | 11,383.803 | 16,384 |
| Look-ahead 2 | 17,961.567 | 19,951.967 | 11,007.568 | 24,576 |
| Look-ahead 4 | 18,732.101 | 21,722.501 | 14,322.802 | 32,768 |

Look-ahead one reduces compute-inclusive time by about 8.88% (1.0974x speedup)
and summed data stall by about 20.52% versus **both** eager comparisons. However,
it completes communication later than unrestricted eager. The scheduler favors
near-term computation instead of maximizing completion of every receive. This
is evidence of a tradeoff inside this model, not evidence that both collective
latency and application time necessarily improve together.

### Buffer case 25: one slot is insufficient for overlap

Restricting the default workload to one 8,192-byte slot makes bounded eager and
all three look-ahead distances finish at 33,720.803 ns versus 19,768.534 ns for
eager: about 70.58% more time. No speculative transfers can be issued while the
current slot is occupied. This slowdown is shared with bounded eager and must
not be attributed solely to the look-ahead selection rule.

### Decimal 1-GB sensitivity

The 1-GB scenarios use 1,000,000,000 bytes per producer, six 128,000,000,000-byte
devices, 16,000,000-byte placement blocks, and the configured chunk counts. They
are timing-only. For eight chunks (scenario 22), eager, bounded eager and
look-ahead two/four finish at 140,862,573.236 ns; distance one finishes at
147,730,862.169 ns. These values depend on uncalibrated startup, access, switch
and compute assumptions. They must not be compared numerically to Figure 11 as
a validated reproduction.

## Answers supported so far

1. **GPU idle/data stalls:** look-ahead can reduce modeled idle and stalls in
   some contention cases, but also makes them worse in others.
2. **Latency:** compute-inclusive time and communication-only completion can
   move in opposite directions. Report both.
3. **Optimal distance:** no universal optimum; different tested scenarios favor
   one, two, or eager scheduling. The tested search is deliberately small.
4. **Chunk size and compute ratio:** both affect pipeline opportunity, but the
   current matrix cannot establish a predictive optimal-distance formula.
5. **HBM capacity:** one slot suppresses look-ahead in these sequential-consumer
   workloads. Required bytes also depend on chunk size and resident data.
6. **Contention:** throttling eager future reads can help critical computation,
   while excessive throttling removes useful overlap. Per-device/switch JSON
   utilization and traces are available to investigate individual cases.
7. **Beyond paper-style overlap:** the case-40 result is against a baseline that
   already overlaps eager DMA and computation; it is not a demand-only artifact.
   The result still needs calibration and broader validation.
8. **Worse workloads:** the matrix contains both slower look-ahead policies and
   buffer-driven slowdowns. All current transfers are eventually consumed, so
   wasted-prefetch counts are zero by workload construction.

## Tiering follow-up: stage, direct, reuse and promote

A separate 32-row sweep now varies HBM residency and reuse for the receive path.
It uses three ranks, six devices, 64 KiB per producer, eight chunks, 1,000 ns
compute per access, one DMA channel per direction, four staging slots, and tight
(32 KiB) or roomy (64 KiB) HBM per rank. All policies matched the staged
baseline's payload digest. Full details are in
[the tiering study](cxl-ccl-tiering.md).

- **One-shot data (`reuse_count=1`)**: stage, direct, reuse, and promote all
  finish at 19,768.534 ns. Direct/reuse/promote use **0 B peak HBM** versus
  24,576 B for staging. This is a capacity win, not a speedup.
- **High reuse, roomy HBM (`reuse_count=8`)**: staging finishes at 131,768.534 ns;
  direct is 1.8645× slower at 245,684.141 ns; the static reuse policy matches
  staging. Repeated CXL reads are expensive, so high-reuse chunks should stay in
  HBM.
- **High reuse, tight HBM (`reuse_count=8`)**: always-staging with capacity
  fallback finishes at 209,507.766 ns (33 fallbacks); promotion finishes at
  165,031.966 ns, **21.2% lower**, with 8,192 B peak HBM instead of 32,768 B.
  Promotion avoids both full-HBM residency and repeated direct reads.
- **Static reuse classification**: `reuse` matches direct for low reuse and
  staging for high reuse, with no promotion copy cost. It is the low-risk policy
  when tensor lifetime is known.

These are model predictions under explicit assumptions, not hardware
measurements. Direct CXL consumption assumes a direct access path that current
GPUs generally do not provide. HBM eviction is not modeled; full HBM causes a
direct fallback rather than a page-migration policy.

### Real benchmark traces

The emulation runner now has a working `-trace-mem` profiler. VectorAdd
(256×256) measured 16 accesses per 64-byte line on average; PolyBench GEMM
(64×64) measured 64. Both profiles were fed to the tiering sweep:

| Benchmark | Reuse | stage roomy | direct roomy | stage tight | promote tight |
| --- | ---: | ---: | ---: | ---: | ---: |
| VectorAdd 256×256 | 16 | 265,768.537 ns | 515,373.494 ns | 453,554.168 ns | **298,571.947 ns** |
| GEMM 64×64 | 64 | 827,768.537 ns | 1,644,768.850 ns | 1,389,106.232 ns | **860,571.948 ns** |

Direct consumption is 1.94× and 1.99× slower than staging at these real reuse
levels. Promotion under tight HBM is 34.2% and 38.0% faster than the
capacity-fallback staging baseline, with 8,192 B peak HBM instead of 32,768 B.
Profiles and sweeps are under `experiments/cxlccl/reuse-profiles/` and
`experiments/cxlccl/results/tiering-vectoradd/` / `tiering-gemm/`.

### ReduceScatter

`workload=reducescatter` supports two reduction modes. `reduction=staged`
(default) requires `tiering=stage`; `reduction=near_memory` lets direct paths
reduce contributions without HBM and reports `near_memory_contributions`. Each
rank owns a contiguous output shard and uses byte-wise XOR for deterministic
functional verification, not floating-point reduction. The default
three-rank/eight-chunk run verifies 2/3/3 reduced chunks and 4/6/6 remote
contributions. A six-rank/eight-chunk run moves 40 remote contributions versus
240 for AllGather and finishes in 23,525.149 ns versus 56,628.928 ns.
Near-memory direct ReduceScatter keeps that timing and uses 0 B HBM instead of
24,576 B. See [the ReduceScatter path](cxl-ccl-reduce-scatter.md).

### Peak-performance baseline

Every result now reports a theoretical lower bound from configured bandwidths
and compute work: `peak_time_ns`, `compute_bound_ns`, `comm_bound_ns`,
`peak_throughput_gbps`, `peak_efficiency`, and `bottleneck`. The default
AllGather configuration has a 16,000 ns compute-bound peak; the staged baseline
at 19,768.534 ns is at about 80.9% of that peak. With compute disabled, the same
configuration is switch-bound at 7,372.8 ns. See
[the peak study](cxl-ccl-peak.md) and
`experiments/cxlccl/results/peak/`.

### Trace replay

The runner can now record ordered access events with `-trace-mem-events`.
Replaying the same VectorAdd 64×64 trace (12,574 events, 772 unique lines) gives
LRU hit rate 0.939 and estimated efficiency 0.745; prefetch-next gives hit rate
0.969 and efficiency 0.832. The GEMM 32×32 trace (6,310 events, 204 lines)
reaches LRU efficiency 0.847 at 256 lines and prefetch-next 0.903. The timing
estimate is serialized and configurable, not cycle-level GPU timing. See
[the trace-replay study](cxl-ccl-trace-replay.md).

### Broad benchmark matrix

`experiments/cxlccl/broad_matrix.py` runs 666 payload-verified configurations:
420 size/chunk/reuse combinations (4–256 KiB, chunks 1–32, reuse 1/4/16),
102 rank/layout combinations (ranks 2/3/6), and 144 HBM-pressure combinations
(0–8× message). All payloads verify; peak efficiency ranges 0.060–0.998. The Go
test matrix additionally runs workload/tiering/reuse/chunk/HBM combinations and
checks payload, peak lower-bound, efficiency, and monotonicity invariants. See
[the broad-matrix study](cxl-ccl-broad-matrix.md).

### More real benchmark reuse profiles

Whole-kernel emulation profiles now cover VectorAdd, PolyBench GEMM, PolyBench
Jacobi2D, Rodinia HotSpot, and Tango Black-Scholes, with mean line reuse from
15.8 to ~64. Each has a tiering sweep under `results/tiering-*`.

## Next research steps

Calibrate GPU DMA startup and directional throughput against measured transfer
curves; vary Doorbell refresh/flush and access latency, compute memory pressure
and consumption order; validate contention against independent reference data;
add near-memory reduction for the staged ReduceScatter path. Cancellation or
partial consumption is needed before studying nonzero wasted-prefetch behavior.
Integrate the newer Akita fabric through an explicit adapter/migration after the
shared model and experiments are stable. Do not infer a hardware improvement
from this initial synthetic sweep.


## Figures

- [HBM slot capacity](../experiments/cxlccl/results/final/figures/buffers.png)
- [Chunk counts at 500 ns compute](../experiments/cxlccl/results/final/figures/chunk_compute_compute500.png)
- [Decimal 1-GB chunk sensitivity](../experiments/cxlccl/results/final/figures/paper_1GB.png)
- [Contention matrix](../experiments/cxlccl/results/final/figures/contention.png)

SVG versions are beside each PNG for export. The matrix plots use scenario IDs;
the matching raw JSON contains all varied parameters. Plot dependency versions
are recorded in `experiments/cxlccl/requirements-plot.txt`.
