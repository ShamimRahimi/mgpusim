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

## Reduction requires staging

`tiering=direct`, `reuse`, and `promote` are rejected for ReduceScatter. A GPU
cannot reduce values that only exist in a remote CXL pool without either staging
the contribution into compute-capable memory or adding near-memory reduction.
The model therefore requires `tiering=stage`. A future near-memory-reduction
experiment can lift this restriction, but it must model the reduction unit and
its bandwidth separately.

## Run

```sh
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/reducescatter.json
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
- `TestReduceScatterRequiresStaging` rejects direct consumption.
- The functional checks run once per remote contribution, so an incorrect
  READY/Doorbell ordering or a missing contribution fails the run.

## Sweep results

`experiments/cxlccl/reduce_scatter.py` runs AllGather and ReduceScatter for
2/3/6 ranks and 4/8/16 chunks. Representative results:

| Ranks | Chunks | Workload | End-to-end | Remote chunks | Reduced chunks | Contributions |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 8 | AllGather | 19,768.534 ns | 48 | 0 | 0 |
| 3 | 8 | ReduceScatter | 13,502.711 ns | 16 | 8 | 16 |
| 6 | 8 | AllGather | 56,628.928 ns | 240 | 0 | 0 |
| 6 | 8 | ReduceScatter | 23,525.149 ns | 40 | 8 | 40 |

ReduceScatter moves its shard only: with six ranks it reads 40 remote
contributions instead of AllGather's 240, at the cost of staged reduction.
Results are in `experiments/cxlccl/results/reducescatter/`. They are model
comparisons, not measured NCCL numbers.

## Limits and next steps

- Byte-wise XOR is not floating-point reduction and does not model rounding.
- Remote contributions include only cross-rank traffic; the local contribution
  is seeded without a CXL transfer or additional compute charge.
- The model does not implement a ring algorithm, ReduceScatter tree, or
  overlapping reduction with the next collective.
- Near-memory reduction, reduction-unit bandwidth, and atomic CXL operations are
  future work.
- The current result is a correctness and cost model, not a measured NCCL
  comparison.
