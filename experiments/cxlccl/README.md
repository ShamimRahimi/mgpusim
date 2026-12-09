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
