#!/usr/bin/env python3
"""Benchmark and score PyTorch's ROCm grouped_mm CK-Tile/hipBLASLt dispatch heuristic.

Runs PyTorch's grouped_mm op benchmark three times, one after another on one GPU:
  nocktile    ROCM_ALLOW_GROUP_GEMM_CK_TILE=0      hipBLASLt on every shape
  heuristic   ROCM_ALLOW_GROUP_GEMM_CK_TILE unset  the heuristic picks per call
  allcktile   ROCM_ALLOW_GROUP_GEMM_CK_TILE=1      CK-Tile on every shape
then reports per dtype:
  heuristic speedup   geomean over shapes of hipBLASLt time / heuristic time (forward + backward)
  heuristic accuracy  share of shapes where the heuristic picked the faster backend, the faster backend being
                      whichever of the CK-Tile-only and hipBLASLt-only runs took less time

The heuristic's choice per shape is read from the installed PyTorch: each shape's forward runs once with the variable
unset, and the profiler shows whether a CK-Tile kernel launched.

The three CSVs and logs go to <out>_<mode>.csv/.log when --out is given, otherwise to a temporary directory.

Example:
  python3 grouped_mm_bench.py --pytorch ~/pytorch --gpu 7 --out results/mi355x
"""

import argparse
import csv
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

ENV_VAR = "ROCM_ALLOW_GROUP_GEMM_CK_TILE"
CK_ENV_VAR = "ROCM_ALLOW_GROUP_GEMM_CK"  # the older CK backend, tried after CK-Tile; unset so "0" means hipBLASLt
MODES = {"nocktile": "0", "heuristic": None, "allcktile": "1"}  # None: unset
CASE = re.compile(r"case(\w+?)_B(\d+)_M(\d+)_N(\d+)_K(\d+)_cuda_dtypetorch\.([a-z0-9]+)")
DTYPES = ("bfloat16", "float16", "float32")


def run_benchmarks(bench_dir, out, tag_filter):
    for mode, flag in MODES.items():
        csv_path = f"{out}_{mode}.csv"
        if os.path.exists(csv_path):
            os.remove(csv_path)  # the op benchmark appends to an existing CSV
        env = {k: v for k, v in os.environ.items() if k not in (ENV_VAR, CK_ENV_VAR)}
        if flag is not None:
            env[ENV_VAR] = flag
        cmd = [sys.executable, "-m", "pt.grouped_mm_test", "--tag-filter", tag_filter, "--output-csv", csv_path]
        print(f"{time.strftime('%T')} start {mode}: {ENV_VAR}={flag or 'unset'}, "
              f"HIP_VISIBLE_DEVICES={env.get('HIP_VISIBLE_DEVICES', 'unset')} -> {csv_path}", flush=True)
        start = time.time()
        with open(f"{out}_{mode}.log", "w") as log, subprocess.Popen(
                cmd, cwd=bench_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
            for line in p.stdout:
                sys.stdout.write(line)
                log.write(line)
        print(f"{time.strftime('%T')} done {mode}: exit {p.returncode} in {time.time() - start:.0f} s", flush=True)
        if p.returncode != 0:
            sys.exit(f"{mode} benchmark failed; see {out}_{mode}.log")


def load(path):
    """{(dtype, case, B, M, N, K): {'fwd': time, 'bwd': time}}; a test repeated in the file keeps its last row."""
    out = defaultdict(dict)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            m = CASE.search(row["Case Name"])
            if m:
                key = (m.group(6), m.group(1), *map(int, m.groups()[1:5]))
                out[key]["bwd" if row["run_backward"] == "True" else "fwd"] = float(row["Execution Time"])
    return out


def heuristic_choices(keys):
    """{shape: True if the installed PyTorch dispatches its forward to CK-Tile} with the env var unset."""
    import torch
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile

    os.environ.pop(ENV_VAR, None)
    os.environ.pop(CK_ENV_VAR, None)
    choices = {}
    for key in keys:
        dtype, _, B, M, N, K = key
        x = torch.randn(B * M, K, device="cuda", dtype=getattr(torch, dtype))
        w = torch.randn(B, N, K, device="cuda", dtype=x.dtype)
        offs = torch.arange(1, B + 1, device="cuda", dtype=torch.int32) * M
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            F.grouped_mm(x, w.transpose(-2, -1), offs=offs)
            torch.cuda.synchronize()
        choices[key] = any("GroupedGemmKernel" in e.key for e in prof.key_averages())
        del x, w, offs
    torch.cuda.empty_cache()
    return choices


def report(out):
    hip, heur, ck = (load(f"{out}_{mode}.csv") for mode in MODES)
    gm = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")
    total = lambda run, key: run[key]["fwd"] + run[key]["bwd"]
    keys = sorted(k for k in hip if all(len(run.get(k, {})) == 2 for run in (hip, heur, ck)))
    if not keys:
        sys.exit("no shape has forward and backward times in all three CSVs")
    skipped = len(set(hip) | set(heur) | set(ck)) - len(keys)
    if skipped:
        print(f"warning: {skipped} shapes lack forward and backward times in one of the CSVs and are left out")
    picks = heuristic_choices(keys)

    header = ["dtype", "shapes", "CK-Tile faster", "heuristic picks CK-Tile", "heuristic accuracy",
              "heuristic speedup", "fwd", "bwd", "heuristic speedup where > 1", "perfect picks",
              "CK-Tile everywhere", "CK-Tile everywhere where > 1"]
    print("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for dt in DTYPES:
        ks = [k for k in keys if k[0] == dt]
        if not ks:
            continue
        ck_speedup = {k: total(hip, k) / total(ck, k) for k in ks}
        heur_speedup = [total(hip, k) / total(heur, k) for k in ks]
        correct = sum(picks[k] == (ck_speedup[k] > 1) for k in ks)
        cells = [dt, len(ks), sum(s > 1 for s in ck_speedup.values()), sum(picks[k] for k in ks),
                 f"{correct / len(ks):.1%} ({correct}/{len(ks)})",
                 f"{gm(heur_speedup):.3f}",
                 f"{gm([hip[k]['fwd'] / heur[k]['fwd'] for k in ks]):.3f}",
                 f"{gm([hip[k]['bwd'] / heur[k]['bwd'] for k in ks]):.3f}",
                 f"{gm([s for s in heur_speedup if s > 1]):.3f}",
                 f"{gm([max(s, 1) for s in ck_speedup.values()]):.3f}", f"{gm(list(ck_speedup.values())):.3f}",
                 f"{gm([s for s in ck_speedup.values() if s > 1]):.3f}"]
        print("| " + " | ".join(map(str, cells)) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pytorch", default="pytorch", help="path to the pytorch checkout (default: ./pytorch)")
    parser.add_argument("--gpu", help="HIP device index for HIP_VISIBLE_DEVICES (default: leave it as is)")
    parser.add_argument("--out", help="prefix for the CSVs and logs, e.g. results/mi355x (default: a temp directory)")
    parser.add_argument("--tag-filter", default="long", help="op benchmark tag (default: long)")
    args = parser.parse_args()

    bench_dir = os.path.join(os.path.abspath(args.pytorch), "benchmarks", "operator_benchmark")
    if not os.path.isdir(bench_dir):
        sys.exit(f"no operator benchmark at {bench_dir}; pass --pytorch <path to the pytorch checkout>")
    if args.gpu is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu)  # before torch is imported; also used for the profiling
    out = os.path.abspath(args.out) if args.out else os.path.join(tempfile.mkdtemp(prefix="grouped_mm_bench_"), "run")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    run_benchmarks(bench_dir, out, args.tag_filter)
    report(out)


if __name__ == "__main__":
    main()
