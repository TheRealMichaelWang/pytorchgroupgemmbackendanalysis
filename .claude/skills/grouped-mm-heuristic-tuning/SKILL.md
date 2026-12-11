---
name: grouped-mm-heuristic-tuning
description: Tune, evaluate or replace the ROCm grouped_mm backend selection heuristic that picks CK-Tile or hipBLASLt per call (should_use_ck_tile_group_gemm in aten/src/ATen/native/cuda/GroupedBlas.cpp, datasheet numbers in device_info.h). Use when changing the M*N*sqrt(K) cutoff or its constant, proposing a new dispatch formula, adding a GPU to device_info.h, scoring heuristic accuracy or speedup from benchmark CSVs, or when the user mentions the dispatch heuristic, crossover, cutoff, accuracy, perfect picks, or ROCM_ALLOW_GROUP_GEMM_CK_TILE unset.
---

# grouped_mm backend selection heuristic

How PyTorch's ROCm grouped_mm chooses between the CK-Tile backend and the hipBLASLt fallback, which data is the
ground truth, how a rule is scored, and what has been tried. Paths are relative to the PyTorch checkout unless they
say otherwise.

## The code

- **Dispatch** (`aten/src/ATen/native/cuda/GroupedBlas.cpp`): CK-Tile, then CK (`ROCM_ALLOW_GROUP_GEMM_CK=1`), then
  the hipBLASLt fallback (`offs.cpu()` host sync, one GEMM per group). CK-Tile runs when
  `ROCM_ALLOW_GROUP_GEMM_CK_TILE` is not `0`, the arch is supported, `ck_tile_group_gemm_supported` accepts the call
  (group count, 32-bit sizes and strides, 16-byte aligned contiguous dims), and either the variable is `1` or
  `should_use_ck_tile_group_gemm` says yes. Unset means the heuristic decides. `Context::rocmAllowGroupGemmCkTile()`
  returns `std::optional<bool>`.
- **The rule** (`should_use_ck_tile_group_gemm`): CK-Tile iff the forward GEMM's per-group
  `M * N * sqrt(K) <= 3.165e-13 * (TFLOPS(dtype) * 1e12 * DRAM_GB/s * 1e9)^0.75`. In the 2D cases one dim is the jagged
  total and is divided by the group count. Every call evaluates the forward GEMM's dims (dX and dW recover them from
  their layout), so with the op benchmark's layout a layer's forward, dX and dW pick the same backend; other layouts
  may not.
- **Hardware inputs** (`aten/src/ATen/native/hip/ck_tile_group_gemm/device_info.h`): datasheet TFLOPS per dtype and
  DRAM bandwidth, looked up by `gcnArchName` and CU count. gfx950 uses MI355X; gfx942 uses MI300A at 228 CUs and
  MI300X otherwise. Resulting cutoffs:

  | GPU | bf16 and fp16 cutoff | fp32 cutoff |
  |---|---|---|
  | MI355X | 5.35e8 | 6.69e7 |
  | MI300X | 2.40e8 | 5.05e7 |

- **Tests that pin the behavior:** `test/test_matmul_cuda.py::test_grouped_gemm_rocm_ck_flag` checks `=0`, `=1` and
  unset. Unset must pick CK-Tile for size (4, 16, 32, 64) and hipBLASLt for (2, 4096, 4096, 4096), whose
  M * N * sqrt(K) is above every GPU's cutoff. A new rule must keep both true on every supported GPU.

## Ground truth

- **Definition of accuracy:** the share of shapes where the rule picks the faster backend for forward plus
  backward, where "faster" comes from runs that forced each backend on every shape (`=1` and `=0`). Never derive
  the right answer from a heuristic-on run compared with hipBLASLt.
- **Primary data** (Nov 12, CK-Tile on every shape vs hipBLASLt, op benchmark long tag):
  `/workspace/mi355_cktile.csv`, `/workspace/mi355_default.csv`, `/workspace/mi300_cktile.csv`,
  `/workspace/mi300_default.csv`. `mi300_cktile.csv` holds two blocks: the first is actually hipBLASLt, so use the
  second (partial) block. Files under `/workspace/proposeheuristicbenchmarks/` named "cktile" are heuristic runs,
  not CK-Tile-only runs.
- **Clean MI355X triples** (same GPU, three modes): `/workspace/rerun10/gpu{1,2,4}/mi355x_{nocktile,heuristic,allcktile}.csv`.
  Use them as a second check, not for fitting.
- **Which backend the rule picked:** compute it from the rule and the datasheet numbers, or profile the forward
  with the variable unset and look for a `GroupedGemmKernel` launch (what `grouped_mm_bench.py` does). Never infer it
  by matching latencies: misses are mostly shapes where both backends are within noise.

## Scoring a rule

Report per GPU and dtype, MI355X bf16 and fp16 first, accuracy before anything else:

1. Accuracy, with the count (for example 94.6% (123/130)).
2. Geomean speedup over hipBLASLt only, forward plus backward (also forward and backward separately).
3. Perfect-pick ceiling (geomean of max(CK-Tile speedup, 1)) and CK-Tile everywhere, for context.
4. On the missed shapes: geomean against the right pick and against hipBLASLt only, plus the worst single miss.

Rules for proposing a change:

- A new rule must beat the current rule's accuracy under nested leave-one-config-out (hold out each MoE model
  config) before it is proposed. State every accuracy drop in any group explicitly; never call a trade-off a match.
- Keep the form generalizable: hardware inputs from the datasheet (no per-GPU fitted constants beyond the one global
  constant), no per-shape tables. It must hold on MI300X too, and MI300X data has to come from an MI300X machine.
- Give one recommendation with its numbers. Revise only on new evidence and say what changed.

Run the full comparison on a real GPU with `grouped_mm_bench.py` in this repo (three modes, about 70 minutes each on
MI355X, prints accuracy and speedups per dtype).

## Measuring

- Check `amd-smi process` in its own command before every GPU run and use a GPU with no processes. Never chain the
  check and the run, and never run two benchmarks on one GPU. HIP device numbers are not amd-smi numbers.
- Run all three modes on the same GPU. Cross-GPU comparisons carried enough noise to flip results.
- The hipBLASLt path is host-bound on small shapes, and host CPU clock dips read 1.5-2.5x slow there. Use long
  windows or the minimum of fresh-process repeats, and expect noise on any shape near the crossover.
- State whether `ROCM_ALLOW_GROUP_GEMM_CK_TILE` is `0`, `1` or unset next to every command and every result. Leave
  `ROCM_ALLOW_GROUP_GEMM_CK` unset.

## Results so far

Current rule, accuracy on the Nov 12 ground truth:

| GPU | bf16 | fp16 | fp32 |
|---|---|---|---|
| MI355X | 95.4% | 94.6% | 98.5% |
| MI300X | 92.0% | 91.0% | 86.9% |

Clean MI355X runs (Dec 3, average of three GPUs, geomean over 130 shapes per dtype, vs hipBLASLt only):

| dtype | accuracy | heuristic | forward | backward | perfect picks | CK-Tile everywhere | slower backend every time |
|---|---|---|---|---|---|---|---|
| bf16 | 94.9% | 1.116 | 1.138 | 1.105 | 1.116 | 0.958 | 0.858 |
| fp16 | 92.8% | 1.123 | 1.138 | 1.117 | 1.126 | 0.980 | 0.870 |
| fp32 | 98.5% | 1.004 | 1.008 | 1.002 | 1.003 | 0.877 | 0.874 |

On missed shapes the rule runs at 0.960 (bf16), 0.943 (fp16) and 0.983 (fp32) of the right pick, and at 0.992,
0.989 and 1.000 of hipBLASLt only.

Tried and not adopted:

- Formulas with one fitted constant and other exponents or terms (one-kappa variants, `2 * M * N * K / peak_FLOPS
  <= 26 us`): explored on the ground truth and not adopted.
- A roofline rule with an output-write term: matched on aggregate speedup but was 1-2 points less accurate on
  MI355X, and a real run gave 88-89%.
- Keying `device_info.h` on arch and CU count (adopted) did not change any MI355X or MI300X decision; partitioned
  modes (CPX and others) are not handled specially.
