#!/usr/bin/env python3
"""CLI contract inspection and end-to-end pipeline smoke test for lmflow-ncnn."""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import generate_test_model as gtm  # noqa: E402


def run_contracts(cli: str, plugin_dir: str):
    env = dict(os.environ, LMFLOW_KERNEL_PATH=plugin_dir)
    cmd = [cli, "kernels", "--json", "--contracts"]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    data = json.loads(res.stdout)
    kernels = {k["name"]: k for k in data.get("kernels", [])}
    for required in ("NcnnInfer", "SyntheticTensorSource", "TopKClassify"):
        assert required in kernels, f"Missing kernel {required} in {sorted(kernels)}"
        c = kernels[required]["contract"]
        assert c.get("status") == "declared", (required, c)
    ni = kernels["NcnnInfer"]["contract"]
    assert [p["type"] for p in ni["inputs"]] in (["any"], ["Buffer"]), ni
    assert [p["type"] for p in ni["outputs"]] == ["Buffer"], ni
    ss = kernels["SyntheticTensorSource"]["contract"]
    assert ss["inputs"] == [], ss
    assert [p["type"] for p in ss["outputs"]] == ["Buffer"], ss
    tk = kernels["TopKClassify"]["contract"]
    assert [p["type"] for p in tk["inputs"]] == ["Buffer"], tk
    assert [p["type"] for p in tk["outputs"]] == ["Str"], tk
    print("PASS: cli_ncnn_contracts verified NcnnInfer, SyntheticTensorSource, TopKClassify")


def run_pipeline(args):
    os.makedirs(args.out_dir, exist_ok=True)
    out_jsonl = os.path.join(args.out_dir, "results.jsonl")
    trace_json = os.path.join(args.out_dir, "trace.json")
    dot_path = os.path.join(args.out_dir, "graph.dot")
    env = dict(os.environ, LMFLOW_KERNEL_PATH=args.plugin_dir)
    cmd = [
        args.cli, "run", args.yaml,
        "--json",
        "--trace", trace_json,
        "--diag-dot", dot_path,
        "--",
        f"param_path={pathlib.Path(args.param).as_posix()}",
        f"bin_path={pathlib.Path(args.bin).as_posix()}",
        "num_frames=8",
        "height=16",
        "width=16",
        "executor_threads=2",
        "max_in_flight=2",
        "ncnn_threads=2",
        "use_vulkan=false",
        "vulkan_fallback_cpu=false",
        f"output_path={pathlib.Path(out_jsonl).as_posix()}",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    summary = json.loads(res.stdout)
    assert summary.get("ok") is True, summary
    counters = summary.get("counters", {})
    assert counters.get("ncnn.model_loads") == 1, counters
    assert counters.get("ncnn.inferences") == 8, counters
    assert counters.get("ncnn.classified") == 8, counters
    assert os.path.isfile(trace_json) and os.path.getsize(trace_json) > 0
    assert os.path.isfile(dot_path) and os.path.getsize(dot_path) > 0
    with open(out_jsonl, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) == 8, f"Expected 8 classified rows, got {len(rows)}"
    rows_by_frame = {r["frame_index"]: r for r in rows}
    max_score_err = 0.0
    for fidx in range(8):
        row = rows_by_frame[fidx]
        frame = gtm.make_synthetic_frame(fidx, 3, 16, 16)
        ref_logits = gtm.tiny_reference_forward(frame, 16, 16)
        ref_top_idx = max(range(4), key=lambda i: ref_logits[i])
        ref_top_val = ref_logits[ref_top_idx]
        ref_sum = sum(ref_logits)
        ref_l2 = math.sqrt(sum(v * v for v in ref_logits))
        assert row["top_class"] == ref_top_idx, (fidx, row, ref_top_idx)
        score_err = abs(row["top_score"] - ref_top_val)
        max_score_err = max(max_score_err, score_err)
        assert score_err < 1e-4, (fidx, score_err)
        assert abs(row["sum"] - ref_sum) < 1e-4, (fidx, row["sum"], ref_sum)
        assert abs(row["l2_norm"] - ref_l2) < 1e-4, (fidx, row["l2_norm"], ref_l2)
        assert row["model_loads"] == 1, row
    print(f"PASS: cli_ncnn_pipeline_smoke (8 frames verified, max_score_err={max_score_err:.2e}, counters={counters})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["contracts", "pipeline"], required=True)
    p.add_argument("--cli", required=True)
    p.add_argument("--plugin-dir", required=True)
    p.add_argument("--yaml", default="")
    p.add_argument("--param", default="")
    p.add_argument("--bin", default="")
    p.add_argument("--out-dir", default="")
    args = p.parse_args()
    if args.mode == "contracts":
        run_contracts(args.cli, args.plugin_dir)
    else:
        run_pipeline(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
