# CXL-CCL experiments

See [the model document](../../docs/cxl-ccl-model.md) for assumptions, metric
semantics and limitations. These are architecture-level synthetic experiments,
not hardware measurements or a validated reproduction of the paper's figures.

From the MGPUSim repository root:

```sh
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/allgather-baseline.json
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/allgather-prefetch2.json -trace
python3 experiments/cxlccl/run.py --full --output /tmp/cxl-ccl-new-results
python3 experiments/cxlccl/plot.py /tmp/cxl-ccl-new-results/summary.csv --output /tmp/cxl-ccl-plots
```

The sweep creates results.jsonl (full metrics/configuration), summary.csv and
provenance.json with source hashes and Git status. Output directories containing
results are rejected. Plotting uses matplotlib; sweeps use only standard Python.

Policies: eager baseline (prefetch disabled), bounded_eager with matched HBM
budget, lookahead-1/2/4. A configurable distance can be set in JSON. Demand-only
is a diagnostic option, never the paper-style baseline. The full sweep includes
functional repeated iterations, chunk counts 1/2/4/8/16/32, compute times,
slot capacity, ranks/devices, DMA channels, switch/device bandwidths, delayed
producers, producer-consumer, and a decimal 1-GB-per-producer AllGather scenario.
Large-message records have functional=false and no payload correctness claim.

`results/` preserves the first exploratory sweep. `results/validated/` preserves
the intermediate validation run. `results/final/`
contains the sweep after whole-pool producer placement, analytical checks and
configuration allocation bounds. Interpret each using its own configuration and
source hashes. See [results analysis](../../docs/cxl-ccl-results.md).

## Tiering benchmark

The tiering sweep compares `stage`, `direct`, `reuse`, and `promote` receive
policies with an explicit per-rank HBM budget and reuse count. It verifies that
every policy produces the staged baseline's payload digest and reports HBM
residency, direct accesses, promotions and capacity fallbacks.

```sh
python3 experiments/cxlccl/tiering.py
```

Outputs are written to `experiments/cxlccl/results/tiering/`. The analysis and
the measured crossover are in [the tiering study](../../docs/cxl-ccl-tiering.md).
The Go microbenchmarks are:

```sh
go test -mod=readonly -run '^$' -bench 'BenchmarkTiering' ./amd/timing/cxlccl/research
```

## Real benchmark reuse profiles

`-trace-mem` records translated memory accesses from an emulation benchmark and
writes a per-chunk reuse profile. Two committed profiles are:

```sh
go run ./amd/samples/vectoradd -width 256 -height 256 -trace-mem \
  -trace-mem-output experiments/cxlccl/reuse-profiles/vectoradd-emu.json \
  -trace-mem-chunks 8 -disable-rtm

go run ./amd/samples/polybench_gemm -size 64 -arch cdna3 -gpu mi300x -trace-mem \
  -trace-mem-output experiments/cxlccl/reuse-profiles/polybench-gemm-64-emu.json \
  -trace-mem-chunks 8 -disable-rtm
```

Feed a profile to the tiering sweep:

```sh
python3 experiments/cxlccl/tiering.py \
  --reuse-profile experiments/cxlccl/reuse-profiles/vectoradd-emu.json \
  --output experiments/cxlccl/results/tiering-vectoradd
```

`experiments/cxlccl/reuse_trace.py` extracts the same profile shape from
Accel-Sim `.traceg` directories. The shipped `.traceg` files are small fixtures;
the emulation profiles cover whole vectoradd/GEMM kernels.

## Peak-performance baseline

`-peak` computes the theoretical lower bound for one configuration without
running the simulation. `experiments/cxlccl/peak.py` sweeps workloads, ranks,
chunks, bandwidths, reuse, and compute:

```sh
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/allgather-baseline.json -peak
python3 experiments/cxlccl/peak.py
```

Results go to `experiments/cxlccl/results/peak/`. Every normal result also
contains `peak` and `peak_efficiency`, and every sweep CSV records
`peak_time_ns`, `compute_bound_ns`, `comm_bound_ns`, `peak_bottleneck`, and
`peak_efficiency`. See [the peak study](../../docs/cxl-ccl-peak.md).

## Optional progress output

Add `-progress` to print human-readable checkmarks and periodic status to
stderr. Stdout remains valid JSON, so scripts are unaffected:

```sh
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/allgather-baseline.json -progress
```

It prints config/peak confirmation, iteration start/end, periodic event ticks
with simulated time and consumed/total chunks, and completion. It is off by
default. `research.RunWithProgress` exposes the same callback for Go callers.

## Workload and memory-size matrix

`workload_matrix.py` runs AllGather, ReduceScatter, and producer-consumer across
4 KiB, 64 KiB, and 1 MiB messages, chunks 4/8/16, reuse 1/16, comparing staged
and `oracle` policies where valid:

```sh
python3 experiments/cxlccl/workload_matrix.py
```

Outputs go to `experiments/cxlccl/results/workload-matrix/`. The `oracle`
policy never stages one-shot chunks: first use is last use, so HBM is not
allocated for them.

## Broad matrix

`broad_matrix.py` expands to 666 verified configurations across three groups:
message 4–256 KiB, chunks 1–32, reuse 1/4/16; ranks 2/3/6; and HBM budgets
0–8× message. It includes AllGather, ReduceScatter staged/near-memory, and
producer-consumer variants.

```sh
python3 experiments/cxlccl/broad_matrix.py
```

Outputs go to `experiments/cxlccl/results/broad-matrix/`. See
[the broad-matrix study](../../docs/cxl-ccl-broad-matrix.md). The Go test suite
also has a parameterized matrix (`matrix_test.go`) covering workloads, tiers,
reuse, chunks, HBM budgets, payload verification, and peak invariants.

## Trace recording and deterministic replay

Record ordered access events once, then replay the same trace under different
cache/prefetch/cold-bypass policies:

```sh
go run ./amd/samples/vectoradd -width 64 -height 64 \
  -trace-mem -trace-mem-events \
  -trace-mem-events-output experiments/cxlccl/reuse-profiles/vectoradd-64-events.jsonl \
  -trace-mem-output /tmp/vectoradd-profile.json \
  -trace-mem-chunks 8 -disable-rtm

python3 experiments/cxlccl/trace_replay.py \
  --trace experiments/cxlccl/reuse-profiles/vectoradd-64-events.jsonl \
  --output experiments/cxlccl/results/trace-replay
```

The replay reports hit rate, evictions, prefetches, useful prefetches, bypassed
lines, fetched bytes, a serialized `estimated_time_ns`, and `peak_efficiency`
against an ideal all-hit cache. Latency/bandwidth assumptions are configurable:
`--hit-latency-ns`, `--miss-latency-ns`, `--prefetch-latency-ns`, and
`--bandwidth-gbps`. A trace hash is recorded in `provenance.json`. Collected
results are under `results/trace-replay/` and `results/trace-replay-gemm/`. See
[the trace-replay study](../../docs/cxl-ccl-trace-replay.md).

## ReduceScatter

```sh
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/reducescatter.json
go run ./amd/samples/cxlccl -config experiments/cxlccl/configs/reducescatter-near-memory.json
python3 experiments/cxlccl/reduce_scatter.py
```

Default ReduceScatter requires staged reduction. Setting `"reduction":
"near_memory"` allows direct/oracle/reuse/promote paths to reduce without HBM;
those contributions are reported as `near_memory_contributions`. The sweep
compares AllGather, staged ReduceScatter, and near-memory direct ReduceScatter
for 2/3/6 ranks and 4/8/16 chunks, writing to
`experiments/cxlccl/results/reducescatter/`. See
[the ReduceScatter path](../../docs/cxl-ccl-reduce-scatter.md).
