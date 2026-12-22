#!/usr/bin/env python3
"""Reproducible latency, throughput, and per-process peak RSS benchmark for lmflow-ncnn
using lmflow run --json --trace --diag-dot on synthetic edge_convnet."""

import argparse
import json
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import generate_test_model as gtm  # noqa: E402


def percentile(values, p):
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[idx]


def run_subprocess_with_rss(cmd, env):
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    out_chunks = []
    err_chunks = []
    # Read pipes before wait4 so pipes cannot block.
    stdout_text = proc.stdout.read()
    stderr_text = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        raise RuntimeError(f"Command failed ({status}): {stderr_text}")
    peak_rss_mb = (rusage.ru_maxrss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (rusage.ru_maxrss / 1024.0)
    return stdout_text, stderr_text, wall_ms, peak_rss_mb


def run_config(args, label, param_path, bin_path, exec_threads, max_in_flight, ncnn_threads):
    cfg_dir = os.path.join(args.out_dir, label)
    os.makedirs(cfg_dir, exist_ok=True)
    out_jsonl = os.path.join(cfg_dir, "results.jsonl")
    trace_json = os.path.join(cfg_dir, "trace.json")
    dot_path = os.path.join(cfg_dir, "graph.dot")
    env = dict(os.environ, LMFLOW_KERNEL_PATH=args.plugin_dir)
    cmd = [
        args.cli, "run", args.yaml,
        "--json",
        "--trace", trace_json,
        "--diag-dot", dot_path,
        "--",
        f"param_path={param_path}",
        f"bin_path={bin_path}",
        f"num_frames={args.num_frames}",
        f"height={args.size}",
        f"width={args.size}",
        f"executor_threads={exec_threads}",
        f"max_in_flight={max_in_flight}",
        f"ncnn_threads={ncnn_threads}",
        "use_vulkan=false",
        "vulkan_fallback_cpu=false",
        f"output_path={out_jsonl}",
    ]
    stdout_text, _, wall_ms, peak_rss_mb = run_subprocess_with_rss(cmd, env)
    summary = json.loads(stdout_text)
    assert summary.get("ok") is True, summary

    with open(trace_json, "r", encoding="utf-8") as f:
        trace_obj = json.load(f)
    events = trace_obj.get("traceEvents", trace_obj if isinstance(trace_obj, list) else [])
    infer_ms = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        name = str(ev.get("name", ""))
        args_ev = ev.get("args", {}) or {}
        phase = str(args_ev.get("phase", ""))
        if "ncnn_infer" in name and (phase == "process" or "process" in name):
            infer_ms.append(float(ev.get("dur", 0.0)) / 1000.0)

    fps = (args.num_frames / (wall_ms / 1000.0)) if wall_ms > 0 else 0.0
    return {
        "label": label,
        "frames": args.num_frames,
        "resolution": f"{args.size}x{args.size}",
        "executor_threads": exec_threads,
        "max_in_flight": max_in_flight,
        "ncnn_threads": ncnn_threads,
        "wall_ms": round(wall_ms, 2),
        "fps": round(fps, 1),
        "infer_p50_ms": round(percentile(infer_ms, 50), 3),
        "infer_p95_ms": round(percentile(infer_ms, 95), 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "counters": summary.get("counters", {}),
    }


def main():
    p = argparse.ArgumentParser(description="Benchmark lmflow-ncnn via lmflow run --json --trace")
    p.add_argument("--cli", required=True)
    p.add_argument("--plugin-dir", required=True)
    p.add_argument("--yaml", default=os.path.join(REPO_ROOT, "pipelines", "edge_classify.yaml"))
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "build", "bench_out"))
    p.add_argument("--num-frames", type=int, default=128)
    p.add_argument("--size", type=int, default=224)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model_dir = os.path.join(args.out_dir, "models")
    param_path, bin_path = gtm.write_edge_model(model_dir)
    results = [
        run_config(args, "serial_1x1", param_path, bin_path, 1, 1, 1),
        run_config(args, "serial_1x4", param_path, bin_path, 1, 1, 4),
        run_config(args, "parallel_4x1", param_path, bin_path, 4, 4, 1),
    ]
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
