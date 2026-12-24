# Trace recording and deterministic replay

Status: functional trace replay, 2026-12-24. Record a benchmark's memory
accesses once, then replay the same ordered trace under different
cache/prefetch/cold-bypass policies to measure policy improvements without
rerunning the simulator. This is a hit/miss replay model, not cycle-accurate
timing.

## Record once

The runner's `-trace-mem` profiler can record ordered access events in addition
to the aggregate reuse profile:

```sh
go run ./amd/samples/vectoradd -width 64 -height 64 \
  -trace-mem \
  -trace-mem-events \
  -trace-mem-events-output experiments/cxlccl/reuse-profiles/vectoradd-64-events.jsonl \
  -trace-mem-output /tmp/vectoradd-profile.json \
  -trace-mem-chunks 8 \
  -disable-rtm
```

Each JSONL event has:

- `n`: access order;
- `line`: translated physical address divided by the line size;
- `address`: translated physical address;
- `bytes`: access size;
- `write`: read or write.

`-trace-mem-events-max` caps the number of recorded events (default 1,000,000).
The aggregate profile still records all events even when the ordered trace is
capped. Events are optional; without `-trace-mem-events` the existing profile
behavior is unchanged.

## Replay many times

```sh
python3 experiments/cxlccl/trace_replay.py \
  --trace experiments/cxlccl/reuse-profiles/vectoradd-64-events.jsonl \
  --output experiments/cxlccl/results/trace-replay
```

Parameters:

- `--capacities 16,64,256`: cache capacity in lines;
- `--policies none,lru,prefetch-next,cold-bypass`;
- `--prefetch-distance 1`;
- `--admission-threshold 2` for `cold-bypass`;
- `--line-bytes 64`.

Policies:

| Policy | Behavior |
| --- | --- |
| `none` | No cache; every access fetches a line. |
| `lru` | LRU cache with the chosen capacity. |
| `prefetch-next` | LRU plus prefetch of the next line on a miss. |
| `cold-bypass` | Two-pass admission: lines whose total reuse is below the threshold never occupy cache. This is the cold-data idea: don't cache a line whose first use is its only use. |

The replay writes `summary.csv`, `stats.json`, and `provenance.json` including
the trace SHA-256 hash. Re-running the same trace with new policies produces a
directly comparable table.

## Recorded traces and sample results

Committed ordered traces:

- `experiments/cxlccl/reuse-profiles/vectoradd-64-events.jsonl` (12,574 events);
- `experiments/cxlccl/reuse-profiles/polybench-gemm-32-events.jsonl` (6,310 events).

VectorAdd 64×64:

- unique lines: 772; mean reuse: 16.29; mean reuse gap: 1.04;
- `lru` capacity 16/64/256: hit rate 0.939;
- `prefetch-next` capacity 16/64/256: hit rate 0.969, 387 prefetches and 385
  useful;
- `cold-bypass` threshold 2: no lines bypassed (all recorded lines have reuse at
  least 2).

PolyBench GEMM 32×32:

- unique lines: 204; mean reuse: 30.93; mean reuse gap: 50.49;
- `lru` capacity 16: 0.946; capacity 64: 0.947; capacity 256: 0.968;
- `prefetch-next` capacity 256: 0.984 with 103 prefetches and 101 useful;
- `cold-bypass` threshold 2: one line bypassed.

Results are in `experiments/cxlccl/results/trace-replay/` and
`experiments/cxlccl/results/trace-replay-gemm/`.

## What this lets us measure

1. Record the trace once from the current benchmark run.
2. Change cache/prefetch/admission policy in the replay script.
3. Replay the exact same accesses and compare hit rate, misses, evictions,
   prefetch usefulness, bypassed lines, and fetched bytes.
4. Keep the aggregate reuse profile for the CXL tiering model; both come from
   the same recorded benchmark run.

## Limits and next steps

- Replay is functional, not timing-accurate: no latency, bandwidth, or CXL
  contention cost yet.
- The cache model assumes full-line fetches and simple LRU; it does not yet
  model HBM/CXL tier capacity or writeback.
- Prefetch-next is a simple baseline, not a Snake-style chain prefetcher.
- Next: connect replay metrics (hits/evictions/fetched bytes) to the tiering
  timing model, and add more real benchmark traces.
