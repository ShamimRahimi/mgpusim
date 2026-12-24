# Broad benchmark matrix

Status: architecture-model sweep, 2026-12-24. `experiments/cxlccl/broad_matrix.py`
runs **666** verified configurations across three groups. Every row verifies its
payload digest and records peak time/bottleneck/efficiency. This is not a
hardware measurement.

## Groups

| Group | Rows | Dimensions |
| --- | ---: | --- |
| `size` | 420 | message 4/16/64/256 KiB, chunks 1/4/8/16/32, reuse 1/4/16, 7 workload/tiering variants |
| `layout` | 102 | ranks 2/3/6, devices 6, chunks 4/8/16, reuse 1/16, workload variants |
| `hbm` | 144 | HBM budget 0, 0.25x, 0.5x, 1x, 2x, 8x message, reuse 1/4/16, 8 tiering/workload variants |

Variants include AllGather stage/oracle, ReduceScatter staged/direct-near-
memory/oracle-near-memory, and producer-consumer stage/oracle. The matrix is
deterministic and records source hashes in `provenance.json`.

## Run

```sh
python3 experiments/cxlccl/broad_matrix.py
```

Outputs are under `experiments/cxlccl/results/broad-matrix/`:
`summary.csv`, `results.jsonl`, and `provenance.json`.

## Observed ranges

- All 666 rows pass payload verification.
- Peak efficiency spans 0.060 to 0.998; small or cold messages are far from the
  zero-overhead peak, while compute-heavy warmed workloads approach 0.99.
- With HBM budget 0 and reuse 1, stage, direct, and oracle all fall back to the
  same direct path and finish at the same time:
  AllGather 19,768.534 ns, ReduceScatter 13,502.711 ns.
- The broad matrix confirms the tiering behavior across many sizes/chunk counts,
  not just the single 64 KiB / 8 chunk scenario.

## Go test matrix

`amd/timing/cxlccl/research/matrix_test.go` also runs a fast Go matrix over:

- workloads: AllGather, ReduceScatter, producer-consumer;
- ranks 2/3 (producer-consumer 2), chunks 1/4/8;
- reuse 1/4, HBM 0 or 1 MiB;
- tiering stage/direct/reuse/promote/oracle and ReduceScatter staged/near-memory.

Every combination checks error-free completion, payload verification, measured
time not below peak, and valid peak efficiency. A monotonicity test checks that
peak time does not decrease with message size or reuse.

## Real benchmark reuse profiles

Committed whole-kernel emulation profiles now include:

| Profile | Benchmark | Access/line mean reuse |
| --- | --- | ---: |
| `vectoradd-emu.json` | VectorAdd 256×256 | 16.3 |
| `polybench-gemm-64-emu.json` | PolyBench GEMM 64×64 | ~64 |
| `jacobi2d-16-emu.json` | PolyBench Jacobi2D 16×16 | 34.3 |
| `rodinia-hotspot-8-emu.json` | Rodinia HotSpot 8×8 | 25.1 |
| `tango-blackscholes-1024-emu.json` | Tango Black-Scholes 1024 | 15.8 |

Each profile also has a tiering sweep under `results/tiering-*`.
