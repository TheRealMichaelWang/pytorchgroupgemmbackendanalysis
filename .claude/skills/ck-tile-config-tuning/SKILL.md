---
name: ck-tile-config-tuning
description: Tune the CK-Tile grouped GEMM kernel configs in PyTorch's ROCm grouped_mm backend (aten/src/ATen/native/hip/ck_tile_group_gemm.hip) for gfx950 (MI355X/MI350X) and gfx942 (MI300X). Use when adding, removing or changing tile configs (tile sizes, wave layout, MFMA warp tile, padding, pipelines), when CK-Tile grouped_mm is slower than hipBLASLt on some shapes, or when the user mentions ck_tile configs, kernel tuning, spills, LDS limits, or the load_cost config selection.
---

# CK-Tile grouped GEMM config tuning

How the CK-Tile backend's kernel configs are organized, what limits them, how to measure a change, and what has
already been tried. Paths are relative to the PyTorch checkout unless they say otherwise.

## Where the configs live

`aten/src/ATen/native/hip/ck_tile_group_gemm.hip`:

- `CkTileGroupGemmConfig<M_Tile, N_Tile, K_Tile, M_Warp_Tile, N_Warp_Tile, K_Warp_Tile, M_Warp, N_Warp, PadM, PadN,
  PadK, DoubleSmemBuffer, VectorSizeAB, VectorSizeC>`:
  - `M_Tile x N_Tile`: output tile per workgroup. `K_Tile`: K step per main-loop iteration.
  - `M_Warp_Tile x N_Warp_Tile x K_Warp_Tile`: the MFMA shape each wave uses (for example 32x32x16 or 16x16x32).
  - `M_Warp x N_Warp`: waves per workgroup along M and N (2x2 = 4 waves, 2x4 = 8 waves). Not implied by the other
    sizes: it trades accumulators per lane against MFMAs per data load.
  - `PadM/N/K`: allow that dim to be a non-multiple of the tile. Vector sizes of 0 let CK-Tile pick the widest.
- `CkTileGroupGemmConfigs<Arch, DataType>` holds one list per GEMM type: `Forward` (row-major A, column-major B),
  `GradInput` (dX, row-major A and B), `GradWeight` (dW, 2D x 2D, jagged K, every config pads K), each with
  `Candidates` and an `Unaligned` config, plus a `Fallback` for other layouts. fp16 inherits the bf16 lists.
- Selection, per call, no benchmark tables: `config_fits` drops candidates whose unpadded dims are not tile
  multiples, then `load_cost` (elements of A and B the busiest CU loads, given one persistent workgroup per CU)
  picks the cheapest. List order breaks ties. Unaligned shapes go to `Unaligned`, which must pad M, N and K with
  1-element C vectors (`AcceptsAnyShape` static_assert).

## Hard limits

- **Registers (gfx950, current ROCm compiler).** MFMA accumulators live in arch VGPRs, so a 4-wave tile holds at
  most about 192 accumulators per lane: 256x192 fits, 4-wave 256x256 spills. Use 8 waves (2x4) for 256x256.
- **8-wave configs** use `FourWaveTailCompV3` (fixes CK's 8-wave tail bug) and the direct epilogue (CShuffle is
  wrong for 8 waves), and must not fix `VectorSizeC` (static_assert).
- **LDS.** gfx942 has 64 KB: `(M_Tile + N_Tile) * K_Tile` at most 32K bf16/fp16 or 16K fp32 elements. gfx950 LDS
  bandwidth is the real limit: ds_read_b128 about 200 B/clk/CU, ds_write about 75, direct-to-LDS loads about 64;
  256x192 tiles are LDS-bound (about 87% of MFMA time).
- **gfx942 specifics** (comments in the file): 192-wide tiles only build along a non-contiguous dim, 192x256 with
  32x32x16 warp tiles gives wrong results, and 16x16x32 bf16 warp tiles are usually faster than 32x32x16.
- **Off limits** (the user's rules): inline asm, compiler flags, an older compiler, falling back to hipBLASLt inside
  the backend, and per-shape tables tuned from benchmarks. Never modify CMake or its cache.

## Workflow

1. **Change the config lists** with the Edit tool (never sed or python on source files). Keep a comment on any
   non-obvious candidate saying why it is there.
2. **Update the config coverage test.** `test/test_linalg.py::test_grouped_gemm_ck_tile_config_coverage` asserts
   the exact set of configs that launch, per (arch, CUs, dtype), against `_GROUPED_MM_CK_TILE_CONFIGS`. Update that
   table, and add a case to `_GROUPED_MM_CK_TILE_CASES` if a new config is not reached by any existing case.
3. **Build.** Only `pip install -e . -v --no-build-isolation`, and only with the user's go-ahead: the user normally
   builds. Check memory for build settings first.
4. **Correctness.**
   ```bash
   python test/test_linalg.py -k grouped_gemm
   python test/test_matmul_cuda.py -k grouped_gemm
   ```
   This includes `test_grouped_gemm_rocm_ck_flag` (=1, =0 and unset) and `test_grouped_gemm_ck_tile_bf16_rounding`.
5. **Performance.** See the next section. Compare against the configs before the change, not only against hipBLASLt.
6. **Re-check the dispatch heuristic.** `should_use_ck_tile_group_gemm` in `aten/src/ATen/native/cuda/GroupedBlas.cpp`
   sends a call to CK-Tile when the forward GEMM's per-group M * N * sqrt(K) is at most
   3.165e-13 * (TFLOPS * 1e12 * BW_GB/s * 1e9)^0.75. That constant was fitted on the current configs; faster
   configs move the crossover. Rerun `grouped_mm_bench.py` (this repo) and report heuristic accuracy first, then
   speedup, for bf16, fp16 and fp32.

## Measuring

- **GPU hygiene.** Check `amd-smi process` in its own command before every GPU run and use a GPU with no processes.
  Never chain the check and the run. Never run two GPU benchmarks at once. HIP device numbers are not amd-smi
  numbers; on the MI355X box HIP = KFD NODE_ID - 2 (`amd-smi list`).
- **Noise.** Small shapes swing 1.5-2.5x with host CPU clock dips, and about 1.6% of single passes come out more
  than 10% slow. Use best of 3 (or the fastest of several timed windows) and long windows.
- **Op benchmark, CK-Tile forced.** From `benchmarks/operator_benchmark`:
  ```bash
  HIP_VISIBLE_DEVICES=<HIP id> ROCM_ALLOW_GROUP_GEMM_CK_TILE=1 python -m pt.grouped_mm_test --tag-filter long --output-csv <out>.csv
  ```
  Always state whether `ROCM_ALLOW_GROUP_GEMM_CK_TILE` is set when quoting a command or a result. Leave
  `ROCM_ALLOW_GROUP_GEMM_CK` unset.
- **Full three-mode comparison and heuristic score:** `grouped_mm_bench.py` in this repo (about 70 minutes per
  mode on MI355X).
- **Concurrency check:** `grouped_mm_saturation.py` in this repo times a B-GEMM group against a group of 1.
- **Standalone kernel harness** (MI355X box only, git-ignored): `agent_space/ck/hb.sh <name> "<CFG type>"` builds
  `bench.hip` with one config injected via `-DCFG` and prints register and spill usage from the compiler's
  resource report; `agent_space/eval/` has the estimator. Use it to rule out spilling configs before a full build.

## What has been tried (gfx950 bf16)

- **In the code:** forward 4-wave 256x192, 256x128, 128x192, 128x128; dX and dW 8-wave 256x256x32.
- **Measured but not merged:**
  - A streaming forward kernel (K steps streamed across tiles, LDS-staged output): about +2.5%.
  - CK's `GemmPipelineAgBgCrCompAsyncEightWaves` at 256x256x64, 4x2 waves, 16x16x32 warp tile, CShuffle epilogue
    (forward layout only): added to the 4-wave forward set with load_cost selection, 1.154x geomean over 256x192
    alone on 174 forward shapes where CK-Tile wins, no shape slower, within 0.1% of the best config per shape.
    Needs an adapter: `GroupedGemmKernel`'s 4-argument pipeline call hits the compile-time-tail overload; forward
    it to the tuple overload. Smaller 8-wave tiles are much slower; 256x192 and 128x192 do not compile with it.
- **Failed:**
  - 4 math + 4 load warp-specialized waves: correct, but the 256-register cap at 2 waves per SIMD forces spills.
  - Ring pipeline with direct-to-LDS loads: correct, 1050-1157 TFLOPS, LDS-bound.
  - 8-wave 256x384: register-bound with double-buffered fragments.
  - CK `CompAsync`: correct, about 650 TFLOPS.
  - PF3 register prefetch: spills.
  - Spreading output stores through the main loop: in-order vmcnt makes later load waits include the stores.
- **Reference:** hipBLASLt's best kernel here is MT256x256x64, MI16x16, direct-to-LDS for A and B, PGR2, 4 waves,
  accumulators in AGPRs, about 1550 TFLOPS against CK-Tile's about 1270 at a similar clock. The gap is work per
  cycle, not clock.
- The compiler does not insert vmcnt waits for LDS-DMA before ds_read: place `s_waitcnt` by hand and avoid
  `__syncthreads` (it forces vmcnt(0)).
