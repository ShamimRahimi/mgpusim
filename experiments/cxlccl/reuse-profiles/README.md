# Reuse profiles

These JSON files feed `experiments/cxlccl/tiering.py --reuse-profile`. Each is a
per-chunk reuse count derived from observed memory accesses.

| File | Source | Profile |
| --- | --- | --- |
| `vectoradd-emu.json` | MGPUSim emulation, VectorAdd 256×256, `-trace-mem` | 16 accesses/line |
| `polybench-gemm-64-emu.json` | MGPUSim emulation, PolyBench GEMM 64×64 gfx942, `-trace-mem` | 64 accesses/line |
| `jacobi2d-16-emu.json` | PolyBench Jacobi2D 16×16, tsteps 1 | 34.3 accesses/line |
| `rodinia-hotspot-8-emu.json` | Rodinia HotSpot 8×8, 1 iteration | 25.1 accesses/line |
| `tango-blackscholes-1024-emu.json` | Tango Black-Scholes, 1024 options | 15.8 accesses/line |
| `vectoradd-64-events.jsonl` | Ordered access trace, VectorAdd 64×64 | 12,574 events |
| `polybench-gemm-32-events.jsonl` | Ordered access trace, PolyBench GEMM 32×32 | 6,310 events |
| `vectoradd.json` | Accel-Sim `nvidia/trace/testdata/vectoradd` `.traceg` fixture | 1 access/line |
| `atax-v5.json`, `atax-v6.json` | Accel-Sim atax `.traceg` fixtures | 1 access/line |

The emulation profiles are whole-kernel runs through `amd/samples/runner`; the
`.traceg` files shipped in the repo are small parser fixtures. Regenerate the
emulation profiles with the commands in `../README.md`; regenerate the trace
profiles with:

```sh
python3 experiments/cxlccl/reuse_trace.py \
  --trace-dir nvidia/trace/testdata/vectoradd --chunks 8 \
  --output experiments/cxlccl/reuse-profiles/vectoradd.json
```

The profile is a memory-reuse trace, not a CXL hardware measurement. The chunk
binning is an approximation that maps the observed address range onto the
logical CXL message chunks.
