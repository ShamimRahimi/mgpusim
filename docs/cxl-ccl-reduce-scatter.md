# ReduceScatter reduction path

Status: architecture-model experiment, 2026-12-10. This is a staged functional
and timing model, not a floating-point NCCL implementation and not a hardware
measurement.

## Workload

`workload=reducescatter` models the paper's N-to-N reduction pattern:

- Every rank publishes its complete local contribution into the CXL pool.
- The logical output chunks are partitioned contiguously across ranks:
  `start = rank * chunk_count / ranks`, `end = (rank + 1) * chunk_count / ranks`.
- Each rank seeds its output accumulator with its own local contribution, then
  reads the same output chunks from every other rank.
- A contribution is added to the accumulator only after it becomes READY and is
  staged in HBM. The functional model uses byte-wise XOR so the expected value is
  exact and deterministic; it is a verification surrogate for a floating-point
  sum, not a numerical reproduction.
- `ReducedChunks` counts output chunks owned by the rank;
  `ReductionContributions` counts remote contributions applied.

The layout is chunk-granular: each output chunk is owned by exactly one rank.
This is a model of ReduceScatter's sharding, not a byte-accurate NCCL ring.

## Reduction modes

`reduction=staged` (default) requires `tiering=stage`: remote contributions come
into HBM and are reduced there. `reduction=near_memory` lets direct paths reduce
contributions without allocating HBM; it can be combined with any tiering policy
(`direct`, `reuse`, `promote`, `oracle`, or `stage`). Direct contributions are
counted as `NearMemoryContributions`. The near-memory unit shares the model's
per-contribution compute timing; its bandwidth and latency are not yet separate
parameters. Functional verification still uses byte-wise XOR.

```json
{
  "workload": "reducescatter",
  "reduction": "near_memory",
  "tiering": "direct",
  "chunk_count": 8,
  "reuse_count": 1
}
```

## Run

```sh
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/reducescatter.json
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/reducescatter-near-memory.json
go test -mod=readonly ./amd/timing/cxlccl/research
```

Default result with three ranks, eight chunks, and the standard 64 KiB message:

```text
end-to-end: 13,502.711 ns
rank 0: 4 remote contributions, 2 reduced chunks
rank 1: 6 remote contributions, 3 reduced chunks
rank 2: 6 remote contributions, 3 reduced chunks
payload verified: true
```

The exact time depends on the shared model parameters; the useful invariant is
that the sum of reduced chunks equals `chunk_count` and every remote contribution
is applied exactly once.

The small-config Go benchmark is:

```sh
go test -mod=readonly -run '^$' -bench BenchmarkReduceScatter \
  -benchtime=5x ./amd/timing/cxlccl/research
```

On the development machine it reports roughly 119 µs per run; use it for
relative regression checks, not as a hardware prediction.

## Tests

- `TestReduceScatterStagesAndReduces` checks payload verification, staged-only
  access, contribution counts, reduced-chunk counts, and determinism.
- `TestReduceScatterRequiresStaging` rejects direct consumption without
  near-memory reduction.
- `TestReduceScatterNearMemoryAllowsDirect` and
  `TestReduceScatterNearMemoryOracleMixed` verify direct and mixed oracle paths
  with zero HBM residency.
- The functional checks run once per remote contribution, so an incorrect
  READY/Doorbell ordering or a missing contribution fails the run.

## Sweep results

`experiments/cxlccl/reduce_scatter.py` runs AllGather, staged ReduceScatter,
and near-memory direct ReduceScatter for 2/3/6 ranks and 4/8/16 chunks.
Representative results:

| Ranks | Chunks | Workload | End-to-end | Remote chunks | Reduced chunks | HBM |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 8 | AllGather | 19,768.534 ns | 48 | 0 | 24,576 B |
| 3 | 8 | ReduceScatter staged | 13,502.711 ns | 16 | 8 | 24,576 B |
| 3 | 8 | ReduceScatter near-memory | 13,502.711 ns | 16 | 8 | **0 B** |
| 6 | 8 | AllGather | 56,628.928 ns | 240 | 0 | 24,576 B |
| 6 | 8 | ReduceScatter staged | 23,525.149 ns | 40 | 8 | 24,576 B |
| 6 | 8 | ReduceScatter near-memory | 23,525.149 ns | 40 | 8 | **0 B** |

ReduceScatter moves its shard only: with six ranks it reads 40 remote
contributions instead of AllGather's 240. Near-memory reduction keeps the timing
in this model and removes HBM residency; the reduction unit cost is not
separately modeled yet. Results are in
`experiments/cxlccl/results/reducescatter/`. They are model comparisons, not
measured NCCL numbers.

## Limits and next steps

- Byte-wise XOR is not floating-point reduction and does not model rounding.
- Remote contributions include only cross-rank traffic; the local contribution
  is seeded without a CXL transfer or additional compute charge.
- The model does not implement a ring algorithm, ReduceScatter tree, or
  overlapping reduction with the next collective.
- Near-memory reduction shares per-contribution compute timing; its bandwidth,
  latency, and atomic CXL operations are future work.
- The current result is a correctness and cost model, not a measured NCCL
  comparison.
