#!/usr/bin/env python3
"""Does CK-Tile run the GEMMs of a group together, or effectively one after another?

For every shape in PyTorch's grouped_mm op benchmark with GROUP GEMMs (B = GROUP), times the CK-Tile grouped_mm
forward (ROCM_ALLOW_GROUP_GEMM_CK_TILE=1) on that group and on a group of 1 with the same per-GEMM M, N and K.
If the GROUP-GEMM latency is about GROUP times the 1-GEMM latency, the GEMMs did not overlap.

Writes one CSV row per shape: case, M, N, K, avg_MNK, latency_<GROUP>_gemms_us, latency_1_gemm_us. case is
<model>_<projection>_B<GROUP>_M<M>_N<N>_K<K>, with the model named as in Primus-Turbo, where the op benchmark's MoE configs
come from. avg_MNK is the average M * N * K over the group's GEMMs, all of which have the same shape here.

Example:
  python3 grouped_mm_saturation.py --pytorch ~/pytorch --gpu 7 --out results/mi355x_saturation.csv
"""

import argparse
import csv
import os
import sys

GROUP = 24
WINDOWS = 5  # timed windows per measurement; the fastest is kept, since host CPU load only ever adds time
WINDOW_SECONDS = 0.2
# (n_routed_experts, moe_intermediate_size, hidden_size) -> model, from Primus-Turbo's MoEModelConfigs
# (benchmark/ops/training/config.py)
MODELS = {
    (256, 2048, 7168): "DeepSeek-V3",
    (384, 3072, 7168): "DeepSeek-V4-Pro",
    (128, 3072, 6144): "MiniMax-M3",
    (160, 1536, 5120): "DeepSeek-V2",
    (64, 1408, 2048): "DeepSeek-V2-Lite",
    (8, 16384, 8192): "Grok-2",
    (32, 2880, 2880): "GPT-OSS-20B",
    (128, 2048, 2048): "Qwen3-30B-A3B",
    (128, 4096, 4096): "Qwen3-235B-A22B",
    (8, 14336, 4096): "Mixtral-8x7B",
    (8, 16384, 6144): "Mixtral-8x22B",
    (384, 2048, 7168): "Kimi-K2",
    (224, 1920, 8192): "MoE-1T",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pytorch", default="pytorch", help="path to the pytorch checkout (default: ./pytorch)")
    parser.add_argument("--gpu", help="HIP device index for HIP_VISIBLE_DEVICES (default: leave it as is)")
    parser.add_argument("--out", default="grouped_mm_saturation.csv", help="output CSV (default: %(default)s)")
    args = parser.parse_args()

    # Before torch is imported.
    if args.gpu is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["ROCM_ALLOW_GROUP_GEMM_CK_TILE"] = "1"
    os.environ.pop("ROCM_ALLOW_GROUP_GEMM_CK", None)

    sys.path.insert(0, os.path.join(os.path.abspath(args.pytorch), "benchmarks", "operator_benchmark"))
    import torch
    import torch.nn.functional as F
    from pt.grouped_mm_test import MOE_CONFIGS, moe_shapes
    from torch.profiler import ProfilerActivity, profile

    def make(B, M, N, K):
        x = torch.randn(B * M, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(B, N, K, device="cuda", dtype=torch.bfloat16)
        offs = torch.arange(1, B + 1, device="cuda", dtype=torch.int32) * M
        return lambda: F.grouped_mm(x, w.transpose(-2, -1), offs=offs)

    def latency_us(fn):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        if not any("GroupedGemmKernel" in e.name for e in prof.events()):
            sys.exit("no CK-Tile kernel launched; is this PyTorch built with the CK-Tile grouped_mm backend?")
        for _ in range(5):
            fn()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        iters = max(10, int(WINDOW_SECONDS * 1000 / start.elapsed_time(end)))
        best = float("inf")
        for _ in range(WINDOWS):
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            end.synchronize()
            best = min(best, start.elapsed_time(end) * 1000 / iters)
        return best

    shapes = [(f"{MODELS.get(config, '_'.join(map(str, config)))}_{proj}_B{B}_M{M}_N{N}_K{K}", M, N, K)
              for config in MOE_CONFIGS for proj, B, M, N, K in moe_shapes([config]) if B == GROUP]
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "M", "N", "K", "avg_MNK", f"latency_{GROUP}_gemms_us", "latency_1_gemm_us"])
        for case, M, N, K in shapes:
            group = latency_us(make(GROUP, M, N, K))
            single = latency_us(make(1, M, N, K))
            torch.cuda.empty_cache()
            writer.writerow([case, M, N, K, M * N * K, f"{group:.1f}", f"{single:.1f}"])
            f.flush()
            print(f"{case}: {GROUP} GEMMs {group:9.1f} us, 1 GEMM {single:8.1f} us ({group / single:.2f}x)", flush=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
