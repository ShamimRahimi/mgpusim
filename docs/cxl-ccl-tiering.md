# CXL-CCL tiering: stage, direct, reuse and promote

Status: architectural-model experiment, 2026-12-09. This is not a hardware
measurement and it does not claim that current GPUs can load directly from a CXL
Type-3 pool. It adds an explicit HBM residency model and a reuse-aware
receive policy to the existing CXL-CCL research model.

## Why this exists

The CXL-CCL paper always stages received data in GPU HBM: a producer writes to
the shared CXL pool, a consumer copies the chunk into its receive buffer, and the
kernel computes from HBM. That is necessary when a GPU cannot address CXL memory
directly, but it is not obviously necessary for every chunk:

- an AllGather chunk may be consumed once;
- a capacity-constrained GPU may not have room to stage it;
- a tensor reused across many GEMMs or iterations should be staged.

This experiment separates those cases. It does not replace the CXL-CCL
collective placement or doorbell protocol; it changes what happens after a chunk
becomes READY.

## Policies

`Config.Tiering` selects the receive policy:

| Tiering | Behavior |
| --- | --- |
| `stage` | Existing CXL-CCL behavior: copy every received chunk into HBM and hold it until compute finishes. |
| `direct` | Never allocate HBM for received chunks. Every compute access reads the chunk from CXL. This assumes a direct CXL access path exists; the model represents it as a CXL read with `direct_latency_ns`. |
| `reuse` | Static reuse classification. If `reuse_count <= promotion_threshold`, serve direct; otherwise stage. No promotion cost. |
| `promote` | Dynamic promotion. Start direct; after `promotion_threshold` compute accesses, copy the chunk into HBM if capacity is available, then serve remaining accesses from HBM. If HBM is full, stay direct and count a capacity fallback. |

`ReuseCount` is the number of compute accesses to each received chunk in the
model. The existing CXL-CCL baseline is `ReuseCount=1`, `Tiering=stage`, which
preserves the previous timing and payload behavior.

## HBM residency model

The previous model had only a staging-slot budget (`StagingSlots`,
`StagingBytes`). It did not have a total HBM capacity. This change adds:

- `HBMBytes`: per-rank HBM capacity available to received chunks.
- `hbmInUse`, `hbmPeak`, and `hbmArea`: residency tracking over simulated time.
- `CapacityFallbacks`: stage requests that could not obtain HBM and were served
  directly instead.
- `DirectChunks`, `StagedChunks`, `DirectAccesses`, `StagedAccesses`, and
  `Promotions` per rank.

A staged chunk occupies both a staging slot and `chunk.Size` bytes of HBM until
its final compute access. A direct chunk occupies neither. A promoted chunk
occupies HBM only after the promotion copy.

The model does not evict unrelated resident data. When HBM is full, a stage
request falls back to direct so the simulation cannot deadlock. Eviction and
migration cost are deliberately left to a future model.

## Running the benchmark

From the MGPUSim repository root:

```sh
go test -mod=readonly ./amd/timing/cxlccl/research
go test -mod=readonly -run '^$' -bench 'BenchmarkTiering' ./amd/timing/cxlccl/research

go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/tiering-stage.json
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/tiering-direct.json
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/tiering-promote.json
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/hbm-full.json

python3 experiments/cxlccl/tiering.py
```

The sweep writes `results.jsonl`, `summary.csv`, and `provenance.json` under
`experiments/cxlccl/results/tiering/`. It builds the sample, runs four policies
at reuse counts 1, 2, 4, and 8, with tight and roomy HBM, and verifies that every
policy produces the same payload digest as the staged baseline.

## Measured model results

Configuration: three ranks, six CXL devices, 64 KiB per producer, eight chunks,
1,000 ns compute per access, one DMA channel per direction, bounded eager
staging, four staging slots, 80 GB/s switch. Tight HBM is 32 KiB per rank;
roomy HBM is 64 KiB per rank.

### One-shot data: same time, zero HBM

For `reuse_count=1`, all four policies finish at **19,768.534 ns**:

| Policy | Peak HBM | Direct chunks | Staged chunks |
| --- | ---: | ---: | ---: |
| stage | 24,576 B | 0 | 48 |
| direct | 0 B | 48 | 0 |
| reuse | 0 B | 48 | 0 |
| promote | 0 B | 48 | 0 |

This is the expected result from the architecture analysis: for one-shot data,
staging does not cost much *time* because the CXL link dominates, but it does
cost HBM footprint. Direct consumption saves the full 24,576 B in this scenario
with no modeled slowdown.

### High reuse: staging wins

For `reuse_count=8`, roomy HBM:

| Policy | End-to-end | Time vs stage | Peak HBM |
| --- | ---: | ---: | ---: |
| stage | 131,768.534 ns | 1.0000× | 32,768 B |
| direct | 245,684.141 ns | 1.8645× slower | 0 B |
| reuse | 131,768.534 ns | 1.0000× | 32,768 B |
| promote | 165,031.966 ns | 1.2524× slower | 8,192 B |

Direct access pays the CXL read on every access. Staging pays it once and then
serves accesses from HBM. The static `reuse` policy matches staging for high
reuse, so it avoids the direct-access penalty without giving up correctness.

### Tight HBM: promotion can beat always-staging with fallback

For `reuse_count=8`, tight HBM (32,768 B):

| Policy | End-to-end | Time vs stage | Peak HBM | Promotions | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: |
| stage | 209,507.766 ns | 1.0000× | 32,768 B | 0 | 33 |
| direct | 245,684.141 ns | 1.1727× slower | 0 B | 0 | 0 |
| reuse | 209,507.766 ns | 1.0000× | 32,768 B | 0 | 33 |
| promote | **165,031.966 ns** | **0.7877×** | 8,192 B | 48 | 0 |

`stage` fills HBM and then falls back to direct for later chunks, producing a
mixed and inefficient access pattern. `promote` starts direct, consumes the
first two accesses, then stages only the chunks it can hold. In this model that
is **21.2% lower end-to-end time** than the capacity-fallback staging baseline,
with a quarter of the peak HBM footprint. This is the most interesting result:
under HBM pressure, a promotion policy can outperform unconditional staging
because it avoids both full-HBM residency and repeated direct reads.

### Reuse classification saves HBM without a regression

For `reuse_count=1/2`, the static `reuse` policy selects direct and matches the
direct result. For `reuse_count=4/8`, it selects stage and matches the staged
result with roomy HBM. It has no promotion copy cost and no direct-access
penalty for the cases it classifies. It is the low-risk policy when the framework
knows tensor lifetime.

## Interpretation and limits

- **Direct is a capacity optimization, not a bandwidth optimization.** The CXL
  link dominates both paths. Direct saves HBM residency and one copy; it does
  not make the CXL transfer disappear.
- **High reuse should be staged.** HBM bandwidth and latency are much better than
  CXL for repeated access.
- **Promotion is useful when HBM is tight and reuse is not known in advance.**
  It avoids the full-HBM residency of staging and the repeated CXL reads of
  direct access.
- **Reductions are not covered.** ReduceScatter/AllReduce need local reduction,
  so the current result applies to one-shot/AllGather-style traffic. A reduction
  path needs staging or near-memory reduction.
- **Direct CXL access is an architecture assumption.** Current GPUs generally
  do not load directly from CXL Type-3 memory. The model is valid as a design
  study; it is not a measured hardware result.
- **HBM eviction is not modeled.** Capacity fallback is a safe simulation
  behavior, not a claim about an operating-system page policy.

## Next steps

1. Add ReduceScatter and reduction-aware staging.
2. Add a direct CXL-to-L2 fill path with sector-level fetches, following the
   trimming/sectored-cache idea from NetCrafter.
3. Add Snake-style prefetching for direct accesses so CXL latency is hidden
   before demand.
4. Replace the analytical direct path with MGPUSim's CU/L1/L2/memory hierarchy
   once the policy is stable.
5. Calibrate CXL latency, bandwidth, and HBM pressure against measured hardware.
