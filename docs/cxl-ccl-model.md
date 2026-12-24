# CXL-CCL compute-aware prefetch prototype

Implementation and experiments: 2026-11-20. This is a deterministic architectural
model on MGPUSim's pinned Akita beta.10, not a calibrated H100 or CXL protocol
implementation. The sibling Akita repository and the existing transfer engine
are unchanged. The API migration is intentionally deferred.

## Scope and source

Start with [the repository audit](cxl-ccl-audit.md). The primary design source is
the ICS'26 paper, *CXL-CCL: Inter-Node Collective GPU-Communication Using a CXL
Shared Memory Pool* (DOI `10.1145/3797905.3807846`). This model was originally
implemented against [the authors' arXiv v3](https://arxiv.org/html/2602.22457v3),
particularly Sections 4.3-4.5 and Figure 6. The camera-ready ICS'26 PDF is now
available; the placement equations and chunk ordering used here are unchanged,
but a line-by-line comparison with the camera-ready version remains future work.
The research path uses the working dependency, keeps placement independent of
Akita APIs, and leaves the old engine intact.

The runnable prototype supports producer-consumer, AllGather-style remote
contributions, and staged ReduceScatter. It has an eager baseline, a bounded
eager comparison, optional compute-aware look-ahead, and reuse-aware HBM
tiering. It covers direct HBM-to-pool-to-HBM movement, device and switch
contention, independent directional DMA channels, generation reuse, Doorbell
visibility timing, HBM residency, staged reduction, and compute overlap. See
[the tiering study](cxl-ccl-tiering.md) and
[the ReduceScatter path](cxl-ccl-reduce-scatter.md).

Not implemented here: floating-point numerical reduction (the functional model
uses byte-wise XOR), near-memory reduction, the paper's Naive/Aggregate
ablations, a real InfiniBand transport, CUDA/kernel execution, CXL.cache,
driver-command integration, full-system cache invalidation, protocol packet
overhead, failures/cancellation, HBM eviction, or checkpoint/restore of the
research handler. These are follow-up changes, not implicit capabilities of
this model. Direct CXL consumption is an architecture assumption, not a claim
that current GPUs can load from a CXL Type-3 pool. The older transfer-engine
tests still exercise real MGPUSim driver buffers.

## Code and ownership

- `amd/benchmarks/cxlccl/chunks.go`: immutable message boundaries, count or size.
- `chunklayout.go`: chunk fragments using existing `Layout.RankBlock` placement;
  one independent Doorbell per logical producer/chunk pair; Figure 6 order helper.
- `generation.go`: functional sparse ChunkPool with fragment completion and
  generation checks. It reuses the existing layout/storage abstraction; legacy
  block-level `Pool` remains supported on separate storage.
- `amd/timing/cxlccl/research/config.go`: explicit validated parameters.
- `model.go`: one Akita event handler owns scheduler state, fluid transfers,
  synchronization, compute, and measurement. Single ownership prevents races.
- `peak.go`: theoretical peak-performance lower bound from configured bandwidths
  and compute work; see [the peak study](cxl-ccl-peak.md).
- `prefetch.go`: PrefetchController and internal HBM slot lifecycle.
- `metrics.go`: typed JSON metrics and optional event traces.
- `amd/samples/cxlccl/main.go`: strict JSON configuration and output.
- `experiments/cxlccl`: reproducible inputs, sweeps, results and plotting.

Keeping placement and functional publication independent of the event handler
avoids embedding the older Akita component API in the algorithms. This is not
yet a port-connected replacement for `amd/timing/cxlccl/engine.go`.

## Placement, blocks, chunks and logical output

Pool capacity is ND times device capacity, with consecutive device address
ranges. Legacy SharedBlock retains the supplied Equations 1-3 exactly. In the
producer-consumer workload, the sole producer uses all devices as one group;
RankBlock(0,blockID) then implements the same round-robin formula. In AllGather,
ND must be divisible by the number of ranks, and each producer has an exclusive contiguous
device group. Uneven allocation and ranks greater than ND are rejected rather
than silently inventing a paper allocation strategy.

Placement blocks use `block_bytes`. Chunk boundaries independently partition
`message_bytes`; an uneven final chunk is supported. Chunk fragments stop at
block boundaries, carry message-relative and chunk-relative offsets, and use
existing block placement for pool addresses. A chunk crossing two blocks can
span devices. Fragments inside a DMA operation are serviced in order. The fixed
access latency is charged per fragment; DMA startup is charged once per chunk.
Consequently block size is a meaningful parameter and must be reported.

Per-chunk Doorbells are explicitly allocated round-robin over the producer's
device group, using chunk index for the reserved-region offset. This is a
simulator allocation abstraction, not an additional formula claimed from the
paper. Doorbells occupy reserved bytes, never payload bytes. The functional
pool publishes READY only after all fragments complete. Legacy block Doorbells
and independent chunk Doorbells cannot share the same backing storage.

Figure 6's destination order is represented by RemotePublicationOrder and tested
against its four-rank example. The present AllGather workload publishes each
producer's contribution once, because every receiver needs the same data; its
consumer order is chunk-major, then cyclic remote producer order. It does not
claim to reproduce the destination-specific ReduceScatter publication schedule
in that figure. Local AllGather contributions require no CXL traffic and no
modeled local-copy time. Functional tests verify every remote byte against a
producer/offset pattern. The output digest hashes remote chunk digests in
canonical receiver/consumption order; it is not a native NCCL receive-buffer dump.
The explicit consumption order is identical across all policies.

## Timing, contention and synchronization

Akita SerialEngine dispatches events at picosecond timestamps. Floating point
fluid payload service advances between events; event times round upward to the
next picosecond. No billion-cycle polling loop is required for a 1-GB run.

Each rank has independent read and write logical queues and `dma_channels`
channels per direction. Default concurrency is one per direction. Increasing
channels permits multiple queued operations in flight and out-of-order
completion; this is a configurable abstract concurrency study, not a claim that
one CUDA stream executes multiple memcpy operations simultaneously.
Each active chunk holds a directional channel during startup, per-fragment
access latency and payload service. A GPU also has independent read/write
bandwidth budgets. Producer delays are independently configurable by rank.

Max-min progressive filling shares each active fragment's payload service over:

1. Its device's read or write budget.
2. An optional shared read-plus-write device budget.
3. Its rank's directional DMA bandwidth budget.
4. The global switch payload bandwidth budget.

Rates are recomputed at every state-changing event. Independent devices can
serve reads and writes concurrently; an aggregate budget couples them when
configured. Startup and access latency consume channels but not link payload
bandwidth. No packet/header/encoding overhead or HBM-controller/compute-bandwidth
contention is charged. These abstractions can change conclusions and require
sensitivity analysis or calibration before hardware predictions.

The producer finishes all fragment DMA, then waits `doorbell_flush_ns` before
READY becomes globally visible. Each consumer observes that publication at the
next global `poll_ns` boundary plus `doorbell_refresh_ns`. Poll zero means no
polling wait. This models stale-cache observation as a bounded delay, not an
actual CPU cache. Doorbell transactions are not charged to payload bandwidth.
A data read starts only after observed READY, then becomes READY_IN_HBM only
when its last DMA fragment completes. Computation starts only with that state.
`-trace` exposes these event boundaries for correctness checks.

STALE and READY remain the two memory values. The pool's generation and fragment
progress are internal metadata. Iterations drain computation and all needed
DMA before resetting; old reads, writes, publication and resets are rejected by
generation checks. The public functional reset still requires a quiescent caller;
it cannot inspect external DMA activity. Source values intentionally remain
identical between iterations so payload comparisons are simple; separate tests
also publish different values across generations.

## Policies and HBM staging

`policy=eager` is the default baseline: receive any READY future contribution as
soon as DMA resources permit. Its receiver has enough logical slots for all
remote chunks. It uses the same compute workload, producer timing and resource
sharing as the extension. It is never replaced by a demand-only baseline.

`policy=bounded_eager` preserves that eager selection but obeys the extension's
slot and byte budgets. This separates the effect of bounded memory from the
look-ahead policy. Every result reports actual peak/mean allocation, because
eager ignores configured staging caps. `policy=demand` is diagnostic only.

`policy=lookahead` adds compute-aware selection. For the current consumption index
k, the controller considers k through k+prefetch_distance. Distance counts the
ordered remote producer/chunk contributions, not just the per-producer chunk
number. A candidate must have observed READY. Future requests must also obey
`max_inflight_prefetches`, independent of total directional DMA channels. Demand
requests receive priority over future candidates when resources become free;
active DMA is not preempted. A waiting candidate is reconsidered on state changes.

A slot transitions FREE -> PREFETCH_IN_FLIGHT -> READY_IN_HBM -> IN_USE -> FREE.
The same allocation state covers demand DMA, though only future look-ahead
requests count as prefetch. Bytes and slots are reserved when DMA starts, and
released only after compute completes. If the demanded chunk has no allocation,
one slot and enough bytes are reserved for it before issuing future work. This
prevents delayed-producer cases from deadlocking behind speculative occupancy.
Task identity and state prevent duplicate transfers within a generation.

## Tiering: stage, direct, reuse, promote and oracle

`tiering=stage` is the paper-style baseline: every READY chunk is copied into
HBM and remains resident until its final compute access. `tiering=direct` does
not allocate HBM; each compute access reads the chunk from CXL, with
`direct_latency_ns`. `tiering=reuse` uses the known `reuse_count`: it serves
chunks directly when `reuse_count <= promotion_threshold` and stages the rest.
`tiering=promote` starts direct and, after `promotion_threshold` accesses,
attempts to copy the chunk into HBM for the remaining accesses. `tiering=oracle`
uses known reuse to serve one-shot chunks directly (never allocating HBM for
them) while staging reused chunks. If `hbm_bytes` cannot hold a staged chunk,
the chunk stays direct and the rank reports a capacity fallback.

`hbm_bytes` is a per-rank residency budget, separate from the staging-slot and
staging-byte budgets. `reuse_count=1`, `tiering=stage` preserves the original
timing. The model does not evict unrelated HBM data; capacity fallback is a
deadlock-safe behavior, not an operating-system page policy. The sweep and
measured tradeoffs are in [the tiering study](cxl-ccl-tiering.md).

## Trace recording and replay

`-trace-mem-events` records ordered accesses from an emulation benchmark;
`experiments/cxlccl/trace_replay.py` replays a recorded trace under LRU,
prefetch-next, and cold-bypass policies. The aggregate reuse profile still feeds
the CXL tiering model. See
[the trace-replay study](cxl-ccl-trace-replay.md).

## Optional progress output

The sample CLI accepts `-progress` to emit checkmarks and periodic status to
stderr while keeping stdout as valid JSON. Go callers can use
`RunWithProgress(config, trace, callback)`; `Run` is the no-progress wrapper.
Events include config, iteration start, periodic ticks with events/simulated
time/consumed chunks, iteration done, and complete.

## ReduceScatter

`workload=reducescatter` partitions the output chunks across ranks, seeds each
rank's accumulator with its local contribution, and reads the same output chunk
from every remote rank. `reduction=staged` requires `tiering=stage`;
`reduction=near_memory` allows direct/reuse/promote/oracle paths to reduce
without HBM and reports `near_memory_contributions`. Functional verification
uses byte-wise XOR, not floating-point arithmetic. `reduced_chunks` and
`reduction_contributions` report the staged/direct reduction work. See
[the ReduceScatter path](cxl-ccl-reduce-scatter.md).

## Peak performance baseline

Every result now carries a `peak` object computed from configured bandwidth and
compute work under ideal steady-state assumptions: perfect load balance, perfect
read/write/compute overlap, unlimited HBM, and no startup, access latency,
Doorbell, or protocol overhead. `peak_time_ns` is the minimum achievable time,
`peak_throughput_gbps` is the aggregate bytes divided by that time,
`peak_efficiency` is `peak_time_ns / end_to_end_ns`, and `bottleneck` identifies
compute, switch, device, or GPU. Use `-peak` for a single configuration and
`experiments/cxlccl/peak.py` for the matrix. See
[the peak study](cxl-ccl-peak.md).

`compute_ns` is a serial abstract stage per receiver. Zero is allowed. The
baseline is allowed to overlap eager DMA with this computation too. Therefore
prefetch can only change scheduling, pressure and occupancy; its added value
cannot be credited merely to enabling an overlap withheld from the baseline.

## Configuration and transparent assumptions

JSON overlays DefaultConfig; unknown fields and trailing content are rejected.
Use either chunk_count or chunk_bytes, setting the other to zero. The complete
schema can be printed with `go run ./amd/samples/cxlccl -defaults`. Tiering uses
`tiering`, `hbm_bytes`, `reuse_count`, optional `reuse_counts`,
`promotion_threshold`, and `direct_latency_ns`; ReduceScatter also uses
`reduction` (`staged` or `near_memory`).

All sizes are bytes, rates are decimal bytes/second, and delays are nanoseconds.
The 1-GB configuration uses exactly 1,000,000,000 bytes **per producer**. The
chunk boundary unit tests also cover 1 GiB; these are separate conventions.
The default model assumes 20 GB/s per directional device/GPU budget, a 30 GB/s
shared device budget, 80 GB/s switch payload budget, 500 ns startup, 100 ns
fragment access, 100 ns publication flush and 100 ns refresh/poll interval.
Only the rough 20-GB/s scale has support in the paper's Section 3 description;
the budgets and delays are illustrative assumptions, not fitted measurements.
The paper's CPU 658-ns MLC measurement is not used as GPU DMA latency.

Functional mode allocates sparse pool storage and modeled HBM payloads, checks
every chunk, and emits payload_verified=true and a checksum. It is bounded to
small workloads to protect laptop memory. Large timing-only experiments allocate
no payloads and set payload_verified=false with no checksum. Correctness of the
small configurations does not establish correctness of every future workload.
Configuration bounds also limit tasks, fragments, channels, slots and events;
invalid capacity or unsupported mapping combinations fail explicitly.

## Metrics

Times are ns. Per-rank values use a common iteration interval from submission at
zero to last compute completion. The CSV sums idle/stall/service/overlap and
prefetch counters across ranks, reports mean DMA utilization/mean byte occupancy,
and takes the maximum of per-rank staging peaks. Raw JSON retains every rank
and every device. GPU idle here is time outside modeled compute, including time
when that GPU has DMA active; it is not device power-idle time.

- Collective latency: last required remote receive DMA completion minus submission.
  End-to-end latency additionally includes consuming computation.
- Data stall: demand until HBM availability, accumulated over sequential demands.
  GPU idle: interval minus compute-active time; other idle is idle minus data stall.
- Read DMA sum: summed per-chunk start-to-completion durations, including startup
  and fragment access waits. Read DMA union: time with at least one read active.
- DMA utilization: integrated occupied read+write channels divided by
  `2 * dma_channels * interval`. This includes startup/access waits.
- Device directional utilization: completed payload bytes divided by configured
  directional bandwidth and interval; shared utilization uses aggregate budget.
  A disabled aggregate budget reports aggregate utilization zero, not saturation.
- Switch utilization: all payload read+write bytes divided by switch rate and
  interval. It excludes Doorbell and protocol bytes.
- Overlap: union time per rank with compute and any directional DMA active;
  fraction divides by compute-active time (zero when compute time is zero).
- Prefetch issued/completed: accepted future look-ahead requests / DMA completed.
- Before-demand count: completed strictly before demand. Equal-time completion
  is not an early hit. Hit rate divides this count by all demanded remote chunks.
- Useful: speculative chunks subsequently consumed, whether early or late.
- Late: speculative DMA still active at first demand. A candidate not yet issued
  is a demand miss, not a late prefetch. Equal-time completions may be neither
  early nor late depending on the event state at first demand.
- Tiering: `direct_chunks`/`staged_chunks` count chunks that ever used the direct
  or staged path; a promoted chunk can appear in both. `direct_accesses` and
  `staged_accesses` count compute accesses. `promotions` counts successful
  direct-to-HBM promotions; `capacity_fallbacks` counts stage/promotion requests
  that could not obtain HBM and stayed direct.
- Reduction: `reduced_chunks` counts output chunks owned by a rank;
  `reduction_contributions` counts remote contributions applied to its
  accumulators. Both are zero outside `workload=reducescatter`.
- HBM residency: `peak_hbm_bytes`, `mean_hbm_bytes`, and `hbm_utilization` use
  `hbm_bytes` as the per-rank denominator; utilization is zero when the
  denominator is zero.
- Reuse profile: `reuse_counts` overrides the scalar `reuse_count` per logical
  chunk. It is produced by `experiments/cxlccl/reuse_trace.py` from `.traceg`
  files or by running a benchmark with `-trace-mem`.
- Wasted: issued speculative chunks never consumed. Current workloads consume
  everything, so wasted count must be zero; cancellation is not modeled.
- Occupancy: allocation includes in-flight, resident and IN_USE bytes/slots;
  report time-weighted means and peaks, never release at compute start.

## Tests and reproduction

From `mgpusim`:

```sh
go test -race -mod=readonly ./amd/benchmarks/cxlccl ./amd/timing/cxlccl/...
golangci-lint run ./amd/benchmarks/cxlccl/... ./amd/timing/cxlccl/research/... ./amd/samples/cxlccl/... --timeout=10m --modules-download-mode=readonly
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/allgather-prefetch2.json -trace
python3 experiments/cxlccl/run.py --full --output /tmp/cxl-ccl-new-results
python3 experiments/cxlccl/plot.py /tmp/cxl-ccl-new-results/summary.csv --output /tmp/cxl-ccl-new-plots
```

Plotting requires matplotlib; the runner and sweep script otherwise need no
Python packages. Existing experiment files are never overwritten. Full JSON
configuration, revision, dirty status and Go-source hashes accompany every sweep.
The working tree has not been committed; reproducing it requires these files,
not just HEAD. Run generation scripts only when appropriate: full-repository
lint currently cannot type-check unrelated DNN tests because generated mocks
are absent. Targeted lint and tests pass; no full-repository clean claim is made.

Correctness tests cover fragment coverage and nonoverlap, early READY, STALE
reads, duplicate fragment publication, changed generation payloads, old-generation
requests, delayed producers, delayed DMA, slot reuse, one-slot exhaustion,
policy/iteration output equality, deterministic traces, byte and bandwidth
conservation, fair sharing, disabled-prefetch invariance, and late versus early
accounting. An independent producer-consumer timing test predicts 56 ns receive
completion and 67 ns compute-inclusive completion and matches the simulation.
