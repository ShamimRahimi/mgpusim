# CXL-CCL Research Briefing

**Answers for my supervisor · implementation · benchmarks · results**

Prepared 10 December 2026 · branch `cxl-ccl` · implementation through `fd402fa1`

---

## One-minute summary

We started from the CXL-CCL paper (ICS 2026), which uses a CXL shared-memory pool for cross-node GPU collectives. The paper always copies received data into GPU HBM before compute. This work asks the next question:

> **When should the GPU stage CXL data into HBM, and when can it consume CXL data directly?**

I implemented and benchmarked:

1. **HBM residency + tiering**: `stage`, `direct`, `reuse`, and `promote` receive policies.
2. **ReduceScatter**: a staged reduction path with per-rank output shards.
3. **Real benchmark reuse profiling**: a working `-trace-mem` profiler and two whole-kernel profiles from VectorAdd and PolyBench GEMM.

The strongest result: under tight HBM, promotion is **21.2% faster** than stage-with-fallback in the synthetic sweep, **34.2% faster** with VectorAdd reuse, and **38.0% faster** with GEMM reuse. Direct CXL consumption is **1.86–1.99× slower** when data is reused, which confirms that high-reuse data should be staged.

These are architecture-model predictions, not CXL hardware measurements.

---

## 1. The paper and the question

**CXL-CCL: Inter-Node Collective GPU-Communication Using a CXL Shared Memory Pool** (ICS 2026, DOI `10.1145/3797905.3807846`).

The paper:

- maps a CXL pool through DAX and pins it for GPU DMA;
- interleaves collective data across CXL devices;
- chunks messages and overlaps publication with retrieval;
- uses per-chunk Doorbell semaphores instead of heavyweight locks.

The critical detail for our work: **the GPU does not load directly from CXL memory**. The path is:

```text
producer HBM → CXL pool (cudaMemcpy D2H)
consumer CXL pool → receive buffer in HBM (cudaMemcpy H2D)
GPU kernel reads HBM
```

That is why the supervisor's questions matter: if HBM is full, or if data is used only once, unconditional staging may be wasteful.

---

## 2. Supervisor questions, answered

### Q1. When HBM is full, does the GPU read from CXL memory?

**Not automatically.** HBM is not a cache; it is the GPU's physical memory.

- Normal CUDA allocation fails with out-of-memory when HBM is full.
- Unified Memory can migrate pages to host memory on demand, but that is page-fault driven and platform-dependent.
- Frameworks often offload weights/KV cache explicitly to CPU memory or storage.
- CXL-CCL uses the pool as a **DMA communication buffer**, not as transparent HBM overflow.
- Direct GPU load from CXL would require a CXL.mem path or peer-to-peer mapping that current GPUs generally do not expose.

In our model, HBM capacity is now explicit (`hbm_bytes`). If a staged chunk does not fit, it falls back to direct service and reports a capacity fallback. This is a safe simulation behavior, not an OS page policy.

### Q2. Which is faster: CPU memory, GPU memory, or CXL memory?

There is no single order; it depends on who accesses it and whether latency or bandwidth matters.

| Tier | Direct access | Typical latency | Typical bandwidth | Capacity | Sharing |
|---|---|---|---|---|---|
| GPU HBM | GPU loads/stores | hundreds of ns | ~1–3 TB/s per GPU | 40–80 GB | GPU-private |
| Local CPU DRAM | CPU | ~80–220 ns (paper: 214 ns) | hundreds of GB/s per socket | hundreds of GB–TB | host-coherent |
| CXL pool | CPU via DAX; GPU via DMA/P2P | **658 ns** in the paper (~3.1× local DRAM) | **~20 GB/s** per CXL device/GPU DMA | 768 GB in the paper, scalable | shared across hosts; not fully coherent |

Ordering:

- **CPU load latency:** local DRAM is faster than CXL.
- **GPU compute:** HBM is much faster than anything remote.
- **GPU bulk copy:** HBM internal paths are much faster than PCIe/CXL.
- **Capacity and sharing:** CXL pool wins.

CXL is not “faster memory.” It is a larger, shared, higher-latency tier.

### Q3. Access to CPU memory or access to CXL memory?

- **CPU thread:** local CPU DRAM is faster (214 ns vs 658 ns).
- **GPU DMA:** both go over PCIe. Local CPU DRAM is likely faster per GPU because it avoids the CXL switch hop and may use a wider link. CXL is better for multi-host sharing and aggregate capacity.
- **Remote CPU memory:** requires RDMA/network; CXL can be better there because it avoids the network stack.

So the answer depends on locality and sharing, not just the device name.

### Q4. For one-time data, can the GPU access CXL directly and promote only after a threshold?

This is a good idea, and it is **not in the CXL-CCL paper**. The paper always stages.

I implemented it as four receive policies:

| Policy | Behavior |
|---|---|
| `stage` | Existing CXL-CCL: copy every chunk into HBM. |
| `direct` | Never allocate HBM; every compute access reads CXL. |
| `reuse` | Serve low-reuse chunks direct; stage high-reuse chunks. |
| `promote` | Start direct; after `promotion_threshold` accesses, copy to HBM if capacity allows. |

What the results show:

- For one-shot data, direct saves HBM footprint but does **not** reduce time much; the CXL link dominates either way.
- For reused data, direct is much slower. High-reuse data should be staged.
- Promotion is useful under HBM pressure when reuse is not known in advance.
- Direct consumption assumes a direct CXL access path that current GPUs generally do not provide. The model is an architecture study, not a hardware measurement.

### Q5. Can data move directly from CXL to cache instead of HBM?

Not on current hardware, but it is a valid research direction.

- GPU L2 is on-chip SRAM and is not a DMA destination.
- CXL.mem is host-managed; CXL.cache lets a device cache host memory, not the other way around.
- A direct CXL→L2 path would require GPU CXL.mem support, a CXL Type-2 accelerator, or a memory-side cache in the CXL device/switch.
- If such a path exists, sector-level fetches and prefetching become important; otherwise it over-fetches and thrashes L2.

Future work: model a CXL→L2 fill path, a CXL memory-side cache, and sector-granular fetches. NetCrafter's trimming/sectored-cache ideas and Snake's prefetching are relevant here.

### Q6. How do the three papers combine?

- **CXL-CCL** solves collective placement and synchronization.
- **Snake** solves intra-GPU prefetching and latency hiding.
- **NetCrafter** solves traffic reduction and prioritization on constrained networks.

The missing layer is:

> **When to keep data in CXL, when to stage it in HBM, and how collective semantics and reuse drive that decision.**

That is the layer this work starts to implement. The next steps are near-memory reduction, a CXL→L2/sector path, and connecting the full MGPUSim CU/L1/L2 timing hierarchy.

---

## 3. What I implemented

### 3.1 HBM residency and tiering

- `hbm_bytes`: per-rank HBM budget for received chunks.
- Residency tracking: peak, mean, utilization.
- `direct_chunks`, `staged_chunks`, `direct_accesses`, `staged_accesses`.
- `promotions`, `capacity_fallbacks`.
- Payload verification for every policy.
- New Go benchmarks and unit tests.

### 3.2 ReduceScatter

- `workload=reducescatter`.
- Output chunks partitioned contiguously across ranks.
- Each rank seeds its accumulator with its local contribution.
- Remote contributions are reduced only after staging.
- Functional verification uses byte-wise XOR for deterministic results.
- `reduced_chunks` and `reduction_contributions` metrics.
- Direct/reuse/promote rejected because near-memory reduction is not implemented.

### 3.3 Real benchmark reuse profiler

- Wired the previously unused `-trace-mem` flag.
- Added a profiler at the emulation storage accessor.
- Records translated reads/writes per 64-byte line.
- Emits per-chunk reuse profiles.
- Added `experiments/cxlccl/reuse_trace.py` for existing `.traceg` traces.
- Added committed VectorAdd and PolyBench GEMM profiles.

---

## 4. Benchmark results

### 4.1 Synthetic tiering sweep

Setup: 3 ranks, 6 CXL devices, 64 KiB per producer, 8 chunks, 1,000 ns compute per access, 1 DMA channel, 4 staging slots.

| Reuse | HBM | Policy | End-to-end | vs stage | Peak HBM |
|---:|---|---|---:|---:|---:|
| 1 | tight/roomy | stage | 19,768.534 ns | 1.0000× | 24,576 B |
| 1 | tight/roomy | direct/reuse/promote | 19,768.534 ns | 1.0000× | **0 B** |
| 4 | roomy | stage | 67,768.534 ns | 1.0000× | 32,768 B |
| 4 | roomy | direct | 117,472.675 ns | 1.7334× slower | 0 B |
| 8 | roomy | stage | 131,768.534 ns | 1.0000× | 32,768 B |
| 8 | roomy | direct | 245,684.141 ns | 1.8645× slower | 0 B |
| 8 | tight | stage | 209,507.766 ns | 1.0000× | 32,768 B (33 fallbacks) |
| 8 | tight | **promote** | **165,031.966 ns** | **0.7877×** | **8,192 B** |

**Key result:** tight HBM + high reuse → promotion is **21.2% lower** than stage-with-fallback and uses 75% less peak HBM.

### 4.2 VectorAdd 256×256 (real MGPUSim run)

Measured reuse: about **16 accesses per 64-byte line**.

| Policy | HBM | End-to-end | vs stage | Peak HBM |
|---|---|---|---:|---:|
| stage | roomy | 265,768.537 ns | 1.0000× | 32,768 B |
| direct | roomy | 515,373.494 ns | 1.9392× slower | 0 B |
| reuse | roomy | 265,768.537 ns | 1.0000× | 32,768 B |
| promote | roomy | 298,571.947 ns | 1.1234× slower | 8,192 B |
| stage | tight | 453,554.168 ns | 1.0000× | 32,768 B (36 fallbacks) |
| **promote** | **tight** | **298,571.947 ns** | **0.6583×** | **8,192 B** |

Promotion is **34.2% lower** than stage-with-fallback.

### 4.3 PolyBench GEMM 64×64 (real MGPUSim run)

Measured reuse: about **64 accesses per 64-byte line**.

| Policy | HBM | End-to-end | vs stage | Peak HBM |
|---|---|---|---:|---:|
| stage | roomy | 827,768.537 ns | 1.0000× | 32,768 B |
| direct | roomy | 1,644,768.850 ns | 1.9870× slower | 0 B |
| reuse | roomy | 827,768.537 ns | 1.0000× | 32,768 B |
| promote | roomy | 860,571.948 ns | 1.0397× slower | 8,192 B |
| stage | tight | 1,389,106.232 ns | 1.0000× | 32,768 B (36 fallbacks) |
| **promote** | **tight** | **860,571.948 ns** | **0.6195×** | **8,192 B** |

Promotion is **38.0% lower** than stage-with-fallback.

### 4.4 ReduceScatter vs AllGather

| Ranks | Chunks | Workload | End-to-end | Remote chunks | Reduced chunks | Contributions |
|---:|---:|---|---:|---:|---:|---:|
| 3 | 8 | AllGather | 19,768.534 ns | 48 | 0 | 0 |
| 3 | 8 | ReduceScatter | 13,502.711 ns | 16 | 8 | 16 |
| 6 | 8 | AllGather | 56,628.928 ns | 240 | 0 | 0 |
| 6 | 8 | **ReduceScatter** | **23,525.149 ns** | **40** | 8 | 40 |

ReduceScatter moves only the owned shard: 40 remote contributions instead of 240 at six ranks.

### 4.5 Go microbenchmarks

Small-config runs on the development machine; use for relative regression checks only.

| Benchmark | Time |
|---|---:|
| `BenchmarkTieringStage` | ~317 µs/op |
| `BenchmarkTieringDirect` | ~562 µs/op |
| `BenchmarkTieringPromote` | ~347 µs/op |
| `BenchmarkReduceScatter` | ~119 µs/op |

---

## 5. Code added

### Research model

| File | Purpose |
|---|---|
| `amd/timing/cxlccl/research/config.go` | Tiering, HBM, reuse, promotion, reuse profiles |
| `metrics.go` | HBM, direct/staged, promotion, reduction metrics |
| `model.go` | Tiering state machine, capacity fallback, ReduceScatter |
| `model_test.go` | Payload, policy, HBM, promotion, ReduceScatter tests |
| `model_bench_test.go` | Tiering and ReduceScatter Go benchmarks |

### Real memory profiling

| File | Purpose |
|---|---|
| `amd/emu/storageaccessor.go` | Optional profiler hook on translated accesses |
| `amd/samples/runner/memtrace/profiler.go` | Per-line access profiler and JSON output |
| `amd/samples/runner/memtrace/profiler_test.go` | Profiler tests |
| `amd/samples/runner/runner.go` | Wires `-trace-mem` into the runner |
| `amd/samples/runner/flag.go` | Trace output/chunk/line flags |
| `emusystem/`, `emugpu/` builders | Profiler plumbing |

### Benchmarks and data

| Path | Purpose |
|---|---|
| `experiments/cxlccl/tiering.py` | Tiering sweep, optional real reuse profile |
| `experiments/cxlccl/reduce_scatter.py` | ReduceScatter/AllGather sweep |
| `experiments/cxlccl/reuse_trace.py` | `.traceg` reuse extractor |
| `experiments/cxlccl/reuse-profiles/` | VectorAdd/GEMM and trace profiles |
| `experiments/cxlccl/results/tiering/` | Synthetic sweep |
| `experiments/cxlccl/results/tiering-vectoradd/` | Real VectorAdd sweep |
| `experiments/cxlccl/results/tiering-gemm/` | Real GEMM sweep |
| `experiments/cxlccl/results/reducescatter/` | Reduction sweep |
| `docs/cxl-ccl-tiering.md` | Tiering analysis |
| `docs/cxl-ccl-reduce-scatter.md` | Reduction path |
| `docs/cxl-ccl-model.md` | Updated model scope |
| `docs/cxl-ccl-results.md` | Updated results |

---

## 6. Validation

- `go test -race` passes for the research model, memtrace, `amd/benchmarks/cxlccl`, and `amd/timing/cxlccl`.
- `golangci-lint` reports **0 issues** for the changed research, memtrace, runner, and `amd/emu` packages.
- Every tiering policy produces the same payload digest as the staged baseline.
- ReduceScatter verifies every remote contribution and output shard.
- Both real benchmarks ran through the emulation platform and wrote reuse profiles.
- The sweeps record source hashes and Git state in `provenance.json`.

---

## 7. Limits and next steps

### Limits

- Results are model predictions, not CXL hardware measurements.
- Direct CXL consumption assumes a hardware path current GPUs generally do not provide.
- The memory profiler runs on the emulation platform, not the timing CU/L1/L2 hierarchy.
- ReduceScatter uses XOR for functional verification, not floating-point reduction.
- HBM eviction/page migration is not modeled; full HBM falls back to direct.
- The promotion threshold is workload-dependent.

### Next steps

1. Near-memory reduction for ReduceScatter.
2. CXL→L2 fill path with sector-level fetches.
3. Snake-style prefetching for direct CXL accesses.
4. Connect the full MGPUSim CU/L1/L2 timing hierarchy.
5. Calibrate CXL latency/bandwidth and HBM pressure against hardware.

---

## 8. Reproduce

```sh
cd mgpusim

# Tests
go test -race -mod=readonly \
  ./amd/timing/cxlccl/research ./amd/samples/runner/memtrace \
  ./amd/benchmarks/cxlccl ./amd/timing/cxlccl

# Synthetic tiering
python3 experiments/cxlccl/tiering.py

# Real reuse profile from a benchmark
go run ./amd/samples/vectoradd -width 256 -height 256 -trace-mem \
  -trace-mem-output experiments/cxlccl/reuse-profiles/vectoradd-emu.json \
  -trace-mem-chunks 8 -disable-rtm

# Tiering with a real profile
python3 experiments/cxlccl/tiering.py \
  --reuse-profile experiments/cxlccl/reuse-profiles/vectoradd-emu.json \
  --output experiments/cxlccl/results/tiering-vectoradd

# ReduceScatter
python3 experiments/cxlccl/reduce_scatter.py
```

---

## 9. Commits and branch

Branch: `cxl-ccl`  
GitHub: `https://github.com/ShamimRahimi/mgpusim/tree/cxl-ccl`

| Commit | Message |
|---|---|
| `fd402fa1` | Document ReduceScatter and real benchmark reuse profiles |
| `70b19a4b` | Add ReduceScatter and real-trace tiering benchmarks |
| `d09370b2` | Add staged ReduceScatter and trace-driven reuse profiling |
| `64bdc706` | Document CXL-CCL tiering model and benchmark results |
| `eac229fd` | Add tiering benchmark sweep and measured results |
| `3467471c` | Add HBM residency and reuse-aware CXL tiering |

---

## 10. One-sentence conclusion

> CXL-CCL always stages received data in HBM; this work shows when that is unnecessary, implements reuse-aware staging and a staged ReduceScatter path, and uses real benchmark reuse profiles to demonstrate that promotion under HBM pressure is materially better than unconditional staging while direct CXL consumption is only attractive for low-reuse or capacity-bound data.
