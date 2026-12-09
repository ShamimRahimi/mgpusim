# CXL-CCL repository audit and implementation plan

Audit date: 2026-11-19. Phase 0 plus one isolated Phase 1 prerequisite.
This is an audit of the existing code, not a claim of a complete paper reproduction.
No prefetch performance experiments have been implemented or run.

## Workspace and preserved work

`/Users/shamim.rahimi/project` contains two independent Git repositories; it is
not itself a Git repository.

| Repository | Branch and HEAD | Initial working tree |
| --- | --- | --- |
| `akita` | `main`, `0f53e0d7` | Clean; no untracked files reported |
| `mgpusim` | `cxl-ccl`, `e8223074` | Three modified files; no untracked files reported |

Preserved MGPUSim changes:

- `amd/driver/context.go`: exposes the context PID.
- `amd/timing/cxlccl/engine.go`: translates virtual GPU ranges across potentially noncontiguous pages, validates physical ranges, and copies segmented data.
- `amd/timing/cxlccl/engine_test.go`: tests cross-page publication and transfers using driver-allocated buffers on two emulated GPUs.

The initial diff was 180 insertions and 12 deletions. These changes are useful
integration work, and none of these three files was edited during this step.
No commits, pushes, resets, clean operations, or deletion of experiments occurred.

Relevant history:

- Akita `0294771f`: initial CXL fabric and protocol.
- Akita `0f53e0d7`: bandwidth-limited CXL memory device.
- MGPUSim `3edee3ac`: collective memory placement.
- MGPUSim `88e5665f`: chunk publication and Doorbells.
- MGPUSim `e8223074`: timed chunk transfers.

## Repository map and dependency boundary

Akita is the discrete-event framework. `sim/` owns simulation lifecycle, timing,
messages, typed components, checkpointing, and tracing. `mem/` contains sparse
storage, ideal and banked memory, caches, DRAM controllers, VM, and a streaming
DMA-style `datamover`. `noc/` contains routed switches, packetization, PCIe,
NVLink, mesh, and CXL connectors. `examples/`, `mem/acceptance/`, and
`noc/acceptance/` provide runnable examples and acceptance workloads.
`inspect/`, `monitoring/`, and `daisen/` provide inspection and tracing tools.

MGPUSim contains the AMD emulator (`amd/emu`), driver and command queues
(`amd/driver`), timed compute units and command processor (`amd/timing`), GPU
platform builders (`amd/samples/runner`), and benchmarks (`amd/benchmarks`).
`amd/timing/cp/dma.go` handles host/GPU memory-copy requests;
`amd/timing/rdma` forwards remote GPU memory requests. These RDMA components do
not constitute a calibrated 200-Gb/s InfiniBand transport. The existing `mccl`
benchmark has a ring AllReduce implementation, not a CXL AllGather scheduler.
The NVIDIA trace-driven implementation has H100/A100 configurations but its
own README explicitly says it is experimental and unvalidated.

Both local modules declare Go 1.27.0. The system Go launcher reports 1.26.5;
inside the modules Go selects the cached 1.27.0 toolchain. Tests succeeded
with that toolchain. Dependencies include Ginkgo/Gomega, mockgen, storage and
tracing dependencies; MGPUSim also uses gonum and imaging libraries.

**The sibling checkouts are not currently composed.** MGPUSim pins
`github.com/sarchlab/akita/v5 v5.0.0-beta.10`, with no active local replace or
workspace file. It imports old paths such as `akita/v5/modeling`,
`akita/v5/messaging`, and `akita/v5/simulation`. Local Akita uses
`akita/v5/sim/modeling`, `sim/messaging`, and `sim.MakeBuilder`, a different
component shape, envelope messages, and storage APIs that panic rather than
return errors. A local replace alone will not integrate them. Do not silently
rewrite `go.mod` or migrate the entire GPU simulator as a side effect.

Akita's `AGENTS.md` requires `doc/architecture.md`: immutable Spec, checkpointed
State, shared Resources, typed bound Ports, behavior in middleware, construction
through `modeling.MakeBuilder`, and simulation Initialize before Run. Future
local Akita components must follow these rules. Existing MGPUSim CXL code uses
the older beta.10 construction API.

## Primary reference and what was verified

No CXL-CCL PDF was found in either checkout, including a hidden-file filename
search. The three local PDFs are AMD ISA manuals. The DOI resolves to ACM, but
ACM's landing page and PDF endpoint returned an HTTP 403 challenge. Crossref
metadata and OpenAlex locations led to the authors' arXiv version:

- DOI: https://doi.org/10.1145/3797905.3807846
- Author paper, v3: https://arxiv.org/html/2602.22457v3
- PDF: https://arxiv.org/pdf/2602.22457v3
- Section 4.3: https://arxiv.org/html/2602.22457v3#S4.SS3
- Figure 6: https://arxiv.org/html/2602.22457v3#S4.F6
- Sections 4.4 and 4.5: https://arxiv.org/html/2602.22457v3#S4.SS4 and https://arxiv.org/html/2602.22457v3#S4.SS5

The author HTML was read and Figure 6 was inspected visually. This is the
May 6 arXiv v3, carrying the conference DOI; exact identity with the final ACM
PDF has not been verified. Temporary HTML and Figure 6 are under `/tmp`, not
added to the repositories.

Verified design points: direct DMA using the pinned DAX-mapped region;
sequential device address ranges; software interleaving; per-rank read/write
streams; eager retrieval after readiness; per-chunk two-state Doorbells and
explicit cache-line flush/refresh; and deterministic cyclic publication.
Section 3 describes approximately 20 GB/s for relatively large transfers to a
single device. This is an approximate reported observation, not an extracted
bandwidth curve or a universal per-device calibration. The 214 ns and 658 ns
measurements are CPU MLC access latencies and must not become GPU DMA startup
latencies. Hardware parameters remain configurable and assumptions must be
identified separately from measurements.

## Existing CXL components

| Component / files | Implemented behavior | Limits |
| --- | --- | --- |
| Akita `noc/cxl/cxl.go` | Host-rooted connector using PCIe switches; version/lane presets, overrideable link bandwidth and switch latency; routing | One link setting across topology; no explicit aggregate switch budget or independently configurable host/device link rates |
| Akita `mem/cxlmemprotocol/protocol.go` | Typed host/device roles; aligned 64-byte reads, writes, byte masks, responses and statuses | No CXL.cache coherence or CXL.io model |
| Akita `mem/cxlmemcontroller/{comp,definition,middleware}.go` | Sparse per-device storage, configurable capacity/latency/admission width, shared aggregate read/write credits, in-flight transactions, queuing/backpressure | Device-local offsets; no pool router; no separate directional bandwidth budgets |
| MGPUSim `amd/benchmarks/cxlccl/layout.go` | Configurable ND, DS, ranks, block size, Doorbell region; pool-wide addresses and per-device offsets | No independent chunk placement or collective scheduler |
| MGPUSim `amd/benchmarks/cxlccl/pool.go` | Shared sparse pool, write-before-READY checks, STALE rejection, duplicate publication rejection, reset after quiescence | Functional synchronization; one Doorbell per placement block; no epoch or flush timing |
| MGPUSim `amd/timing/cxlccl/engine.go` | Queued Publish/Consume, timed direct GPU-storage/pool copies, one active transfer per device; independent devices overlap | Bypasses Akita fabric/device controllers and GPU HBM controllers; no per-rank DMA resource cap, streams, compute or switch budget |

### Answers to the initial inspection questions

- **Pool and individual devices:** functional pool and placement exist; timed
  device service exists in both repositories at different abstraction levels.
  They are not connected into one GPU-to-fabric simulation.
- **Switch:** a routed CXL connector exists, but the timed collective path bypasses it.
- **Latency:** configurable in both device and timed transfer models; no measured
  GPU startup latency is established.
- **Bandwidth:** Akita device bandwidth is a shared per-device read/write limit;
  the MGPUSim engine has a uniform bytes/cycle rate independently per device.
  The connector models link contention; a switch aggregate cap is not exposed.
- **Concurrent reads/writes:** Akita pipelines both request types against a shared
  budget. The MGPUSim path serializes both directions on each device, overlapping
  only across devices. Neither is yet the complete per-rank bidirectional DMA model.
- **GPU transfers:** direct physical/translated storage transfers exist; no CPU
  DRAM staging copy is inserted. The new driver-buffer test uses two simulation
  engines sharing storage; it establishes functional integration, not a single
  engine with timed driver commands and coherent GPU memory traffic.
- **Doorbells:** logical two-state publication exists, with no separate timed
  publication flush, consumer cached observation, or generation identity.
- **Chunking:** existing methods call a block a chunk and constrain a transfer to
  `BlockBytes`; independent message partitioning was absent before this step.
- **Streams:** Publish/Consume directions exist, but no stream IDs, stream FIFO
  enforcement, or per-rank read/write DMA resources are modeled.
- **Prefetch:** no communication prefetch controller exists. Instruction-fetch
  comments mentioning prefetch elsewhere in the GPU are unrelated.

### Placement fidelity and ordering

`SharedBlock(data_id)` implements the supplied Equations 1-3:

```
device = data_id % ND
block_on_device = data_id / ND
pool_address = device * DS + DoorbellBytes + block_on_device * BlockBytes
```

N-to-1 still needs globally unique logical IDs for different producers; passing
each producer's local ID to SharedBlock would collide.

`RankBlock(rank, blockID)` uses disjoint contiguous device groups, requiring
`ND % ranks == 0`. It stripes the supplied ID inside that group. Section 4.3
also specifies a cyclic destination order starting at `(rank + 1) % ranks`.
Figure 6 shows rank 0 publishing 01, 02, 03 across devices 0, 1, 0; rank 1
publishes 12, 13, 10 across devices 2, 3, 2. The local contribution is not
published in that illustration. Destination rank and remote publication ordinal
must therefore be distinct fields in the future schedule. The current helper
has no scheduler and its ID must not silently be treated as destination rank.

The prose's instruction to reuse Equations 2-3 within each exclusive range
requires documenting a local device-group index. Do not generalize it to more
ranks than devices or uneven allocation without a named abstraction: the paper
also studies twelve nodes on six devices, outside this helper's supported case.
The chunk planner below deliberately changes none of this placement behavior.

## Missing baseline functionality and proposed architecture

Keep the original eager read policy as the default baseline. A demand-only
consumer may be useful as a diagnostic workload, but cannot substitute for
CXL-CCL-All in the claimed comparison.

Recommended staged design, pending the integration-scope decision:

1. Separate logical message chunks from placement blocks. Resolve every chunk
   into one or more block/device fragments; reserve one Doorbell per logical
   chunk, and publish it only after all fragment writes complete.
2. Add explicit generation and chunk identities. Retain STALE/READY as memory
   values; use internal metadata for fragment progress, ownership, publication
   flush, consumer refresh, and DMA completion. Reset/reuse requires all readers
   and in-flight work to finish, with tests rejecting old-generation requests.
3. Add deterministic per-rank writeStream and readStream queues, directional DMA
   channel limits, per-device read/write and shared limits, and an aggregate
   switch budget. Model backpressure and fair contention in checkpointed State.
   If using a service model first, identify that abstraction and avoid also
   charging the same bandwidth/latency through a fabric adapter.
4. Implement a producer-consumer runner, then an AllGather schedule with unique
   producer IDs, explicit self-copy behavior and verified publication order.
   Add Naive/Aggregate/All only with their actual paper distinctions (sequential
   allocation; block interleaving without overlap; full chunk overlap).
5. Add an abstract event-driven compute stage and optional PrefetchController.
   The baseline remains eager and gets the same compute workload and relevant
   resource limits. Keep separate receive buffers and computation order explicit.

The extension tracks current/next compute chunk, future candidates, readiness,
HBM allocation, in-flight IDs, completions, demand time, and consumption end.
Use distinct settings for `prefetch_distance`, `max_inflight_prefetches`,
`staging_buffer_slots`, and byte capacity; none implies another. Slot states
FREE, PREFETCH_IN_FLIGHT, READY_IN_HBM, and IN_USE are internal metadata.
Release a slot only after compute consumption ends. Demand requests take
precedence over speculative work; prevent duplicate `(epoch, rank, chunk)`
requests and retain STALE candidates without issuing a data read.

**Research constraint:** the eager baseline may already transfer every future
chunk as early as resources permit. Bounded compute-aware scheduling might
reduce contention or occupancy, but cannot be presumed to improve latency.
Require comparisons against the unchanged eager baseline and a resource-matched
bounded eager policy. Report any buffer-budget differences explicitly. If full
receive buffers are architecturally required by AllGather, additional staging
memory must be accounted for rather than hidden. A null or negative result is
valid. HBM compute/DMA bandwidth contention is not currently modeled and must
be added or clearly stated as an experimental limitation.

## Exact file plan

Created in this step (no previous implementation files modified):

- `mgpusim/docs/cxl-ccl-audit.md`: this audit, risks, and staged plan.
- `mgpusim/amd/benchmarks/cxlccl/chunks.go`: immutable, constant-space boundaries
  from either chunk count or chunk size, independent of Layout and Pool.
- `mgpusim/amd/benchmarks/cxlccl/chunks_test.go`: uneven tails, exact coverage,
  validation, integer limits, and independence from device-placement blocks.

Next proposed files, after the API integration decision:

- Extend `mgpusim/amd/benchmarks/cxlccl/layout.go` and `layout_test.go` with
  explicit chunk fragments and separately indexed Doorbells.
- Extend `mgpusim/amd/benchmarks/cxlccl/pool.go` and `pool_test.go` with generation
  safety; preserve existing methods and tests while defining lifecycle semantics.
- Extend `mgpusim/amd/timing/cxlccl/engine.go` and `engine_test.go` incrementally
  with directional resources, visibility events, streams and switch contention,
  preserving the existing virtual-address changes.
- Create `mgpusim/amd/benchmarks/cxlccl/schedule.go` and `schedule_test.go` for
  publication order, unique contributor identity and AllGather output placement.
- Create `mgpusim/amd/timing/cxlccl/prefetch.go`, `prefetch_test.go`, `compute.go`,
  and `metrics.go` for the optional policy, bounded slots, compute and metrics.
- Create `mgpusim/amd/samples/cxlccl/main.go` for a deterministic research runner.
- Create `mgpusim/experiments/cxlccl/{README.md,run.py,plot.py,configs/*.json}`
  and `mgpusim/docs/cxl-ccl-model.md` for sweeps, plots and technical assumptions.

These are planned names, not completed deliverables. A local-Akita integration
will require a separate migration/adapter plan before those component edits.
MGPUSim ignores `*.json`, `*.csv`, `*.png`, and `*.svg`; reproducible tracked
configs and selected results will need narrow `.gitignore` exceptions. Avoid
silently producing ignored experimental artifacts.

## Validation and experiment acceptance criteria

Existing tests were run before the new code:

```
# in akita
go test -mod=readonly ./mem/cxlmemcontroller ./mem/cxlmemprotocol ./noc/cxl
# in mgpusim
go test -mod=readonly ./amd/benchmarks/cxlccl ./amd/timing/cxlccl
```

All five packages passed. Existing coverage includes protocol validation and
checkpoint round trips; shared-host fabric reads/writes; device masks, capacity,
admission, bandwidth, backpressure and checkpoint credits; interleaved layouts;
functional write/READY/read, reset and malformed locations; timed ordering,
waiting-consumer/publisher progress, device parallelism/serialization, invalid
GPU ranges, and the preserved virtual-address/driver-buffer tests.

After adding the planner, both MGPUSim CXL packages passed again, and
`golangci-lint run ./amd/benchmarks/cxlccl/... --timeout=10m --modules-download-mode=readonly`
reported zero issues. No timed model behavior was changed. The 1-GiB planner
coverage test verifies boundaries only; it is not an AllGather performance run
or a decision about the paper's GB unit convention.

Repository merge scripts require clean working trees, install tooling and
generate mocks; running them wholesale would fail on the intentionally preserved
changes. The full repository suites and full-repository lint have not been run.
Future timing changes need event-order tests for data completion, Doorbell
visibility, cached STALE refresh, delayed producers, duplicate requests, old
epochs, bounded slots, in-use protection, delayed DMA, multiple ranks, stream
ordering and exact output equality with prefetch disabled/enabled.

Run deterministic, identical workloads under eager baseline and look-ahead
1/2/4/N. Sweep counts 1/2/4/8/16/32, explicitly named decimal-GB and binary-GiB
message sizes, compute time, ND/ranks, device and switch bandwidth, DMA limits,
and slot/byte capacity. Include zero-compute, already-resident, switch-limited,
delayed-producer and intentionally unused-future-chunk cases. The ordinary
AllGather workload consumes everything; do not claim nonzero wasted transfers
without a workload that actually leaves data unused. End a measurement only
after the defined completion boundary, with canceled/in-flight work accounted for.

## Proposed metric definitions (not instrumented yet)

Record raw event times and counters, configuration, seed, code revisions,
working-tree provenance, model/backend, assumptions, and output checksum in each
result. Define byte units and whether metrics aggregate ranks by sum or maximum.

| Metric | Definition for the proposed runner |
| --- | --- |
| Collective communication latency | Last required receive DMA completion minus collective submission; also report compute-inclusive completion separately |
| GPU idle time | Per-rank measured intervals outside compute; break down data stalls versus other idle causes |
| GPU data stall | Union of intervals from each chunk's demand to availability in HBM, excluding compute for other chunks |
| CXL-to-GPU DMA time | Per-read service start to completion; report summed service time and union busy time separately from queue delay |
| DMA utilization | Sum of occupied channel-time divided by configured channel-count times measurement interval, per rank/direction |
| Device utilization | Read/write serviced bytes divided by corresponding bandwidth times interval; report shared-budget utilization if configured |
| Switch utilization | Aggregate serviced bytes divided by aggregate switch byte budget times interval; specify payload versus protocol bytes |
| Compute/communication overlap | Union duration when compute and transfer service overlap, plus ratio to compute-active duration; zero denominator reported as undefined |
| Prefetch issued/completed | Requests accepted as speculative and those reaching HBM completion, counted separately |
| Prefetch hit rate | Chunks available from completed speculative DMA at demand divided by demanded remote chunks; classify equal-time events explicitly |
| Useful prefetch | Speculative chunks actually consumed; separately count useful chunks completed strictly before demand |
| Late prefetch | Speculative chunks still in flight at first demand; pending candidates never issued are separate misses |
| Wasted prefetch | Issued speculative chunks never consumed by workload end, split into completed/in-flight/canceled |
| HBM staging occupancy | Time integral of allocated slots/bytes divided by interval, plus peaks and per-state occupancy; allocation includes in-flight and IN_USE |

Prefetch completion, timeliness, and usefulness are different attributes. Report
all of them without inferring hits from issue count. No metric in this table is
a measured result of the current implementation.

## Remaining architectural decision

Recommendation: retain the working beta.10 MGPUSim integration for the first
architecture-level experiment and explicitly extend its service model, then
integrate the newer Akita fabric in a separate phase. The alternative is a
substantial MGPUSim API migration before any end-to-end local fabric integration.
The user was asked to choose this scope before further dependent implementation.
Independent chunk-boundary work is safe under either choice.

## Follow-up implementation, 2026-11-20

The user delegated the dependency choice. The working beta.10 MGPUSim path was
selected; no module versions or existing engine files were changed. Independent
chunk placement, generation-aware functional publication, an abstract Akita
research runner, optional compute-aware prefetch, tests, configurations, metrics,
sweeps and plots have now been added. The historical sections above describe
the initial audit; [cxl-ccl-model.md](cxl-ccl-model.md) records the implemented
scope and abstractions, and [cxl-ccl-results.md](cxl-ccl-results.md) records the
initial measurements. The research runner does not use the sibling fabric or
claim full-system GPU/kernel integration. A staged ReduceScatter path, HBM
tiering, and trace-driven reuse profiles were added on 2026-12-10; near-memory
reduction and the paper's ablations remain separate future work.
