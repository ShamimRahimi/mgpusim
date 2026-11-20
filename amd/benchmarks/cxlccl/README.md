# CXL collective memory layout

This package implements the data placement described for CXL-CCL: blocks for
one-to-many and many-to-one operations are striped across all CXL devices;
many-to-many operations give each rank an exclusive group of devices and stripe
that rank's blocks within its group. The first `DoorbellBytes` bytes of every
device are reserved, so data placement starts after the doorbell region. Each
block has a configurable doorbell entry in that reserved region.

`Pool` uses Akita's sparse memory storage to model the order of a chunk write,
READY doorbell signal, and consumer read. Call `Reset` after all readers finish
before reusing the pool for another collective. This is a functional model;
it does not yet issue timed CXL transactions or GPU DMA commands. Connecting
MGPUSim GPU traffic to the CXL device model remains the next integration step.

The `amd/timing/cxlccl` component now accepts physical GPU storage addresses
and runs these transfers as Akita events. It models a configurable startup
latency and bytes-per-cycle rate on each CXL device. Transfers to different
devices overlap; transfers to the same device are serialized. It is a simple
service model, not yet a CXL fabric or PCIe transaction model. A platform
builder and driver API still need to connect real GPU commands to its port.

Paper: [CXL-CCL: Inter-Node Collective GPU-Communication Using a CXL Shared
Memory Pool](https://doi.org/10.1145/3797905.3807846).


## Independent chunks and research prototype

`ChunkPlan` separates communication chunks from placement blocks. `RankChunk`
resolves cross-block fragments and allocates a separate per-chunk Doorbell.
`ChunkPool` checks all fragment completions and generation identities; use
separate backing storage from the legacy block-level Pool.

A configurable Akita event model now lives in `amd/timing/cxlccl/research`,
with the runnable command `go run ./amd/samples/cxlccl`. It includes eager and
bounded eager baselines, optional compute-aware look-ahead, bounded HBM slots,
contention and compute overlap. It is independent of the older timed engine
and does not yet connect to GPU commands or the newer local Akita CXL fabric.
See [the model](../../../docs/cxl-ccl-model.md),
[experiments](../../../experiments/cxlccl/README.md), and
[initial results](../../../docs/cxl-ccl-results.md).
