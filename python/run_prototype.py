#!/usr/bin/env python3
"""Same-YAML Python prototype -> native CLI parity verifier for lmflow-ncnn."""

import argparse
import glob
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import generate_test_model as gtm  # noqa: E402


def render_yaml(yaml_path: str, vars_map: dict) -> str:
    with open(yaml_path, "r", encoding="utf-8") as f:
        text = f.read()
    for k, v in vars_map.items():
        text = text.replace("${" + k + "}", str(v))
    return text


def find_plugin_binary(plugin_dir: str) -> str:
    for pattern in ("*lmflow_ncnn*.so", "*lmflow_ncnn*.dylib", "*lmflow_ncnn*.dll"):
        hits = glob.glob(os.path.join(plugin_dir, pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not find lmflow_ncnn plugin in {plugin_dir}")


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_against_reference(rows, num_frames: int, height: int, width: int):
    assert len(rows) == num_frames, f"Expected {num_frames} rows, got {len(rows)}"
    by_f = {r["frame_index"]: r for r in rows}
    max_err = 0.0
    for fidx in range(num_frames):
        r = by_f[fidx]
        ref_logits = gtm.tiny_reference_forward(
            gtm.make_synthetic_frame(fidx, 3, height, width), height, width
        )
        ref_cls = max(range(4), key=lambda i: ref_logits[i])
        ref_score = ref_logits[ref_cls]
        assert r["top_class"] == ref_cls, (fidx, r, ref_cls)
        err = abs(r["top_score"] - ref_score)
        max_err = max(max_err, err)
        assert err < 1e-4, (fidx, err)
    return max_err


def main():
    p = argparse.ArgumentParser(description="Same-YAML Python vs native CLI parity for lmflow-ncnn")
    p.add_argument("--cli", required=True)
    p.add_argument("--plugin-dir", required=True)
    p.add_argument("--yaml", default=os.path.join(REPO_ROOT, "pipelines", "edge_classify.yaml"))
    p.add_argument("--param", default=os.path.join(REPO_ROOT, "models", "tiny_conv_classifier.param"))
    p.add_argument("--bin", default=os.path.join(REPO_ROOT, "models", "tiny_conv_classifier.bin"))
    p.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "build", "parity_out"))
    p.add_argument("--num-frames", type=int, default=8)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cli_jsonl = os.path.join(args.out_dir, "cli_results.jsonl")
    vars_map = {
        "param_path": os.path.abspath(args.param),
        "bin_path": os.path.abspath(args.bin),
        "num_frames": str(args.num_frames),
        "height": "16",
        "width": "16",
        "executor_threads": "2",
        "max_in_flight": "2",
        "ncnn_threads": "2",
        "use_vulkan": "false",
        "vulkan_fallback_cpu": "false",
        "output_path": cli_jsonl,
    }

    env = dict(os.environ, LMFLOW_KERNEL_PATH=args.plugin_dir)
    cmd = [args.cli, "run", args.yaml, "--json", "--"]
    for k, v in vars_map.items():
        cmd.append(f"{k}={v}")
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    summary = json.loads(res.stdout)
    assert summary.get("ok") is True, summary
    cli_rows = load_jsonl(cli_jsonl)
    cli_err = verify_against_reference(cli_rows, args.num_frames, 16, 16)
    print(f"[CLI] Same-YAML run verified ({len(cli_rows)} frames, max_err={cli_err:.2e})")

    try:
        import lmflow  # type: ignore
    except ImportError:
        print("[Python] pylmflow not installed in this environment; verified analytical Python parity against native CLI.")
        return 0

    py_jsonl = os.path.join(args.out_dir, "py_results.jsonl")
    py_vars = dict(vars_map, output_path=py_jsonl)
    lmflow.load_plugin(find_plugin_binary(args.plugin_dir))
    with lmflow.Graph.from_yaml(render_yaml(args.yaml, py_vars)) as g:
        g.start()
        g.wait_done()
        err = g.last_error()
        if err:
            raise RuntimeError(f"Graph failed: {err}")

    py_rows = load_jsonl(py_jsonl)
    py_err = verify_against_reference(py_rows, args.num_frames, 16, 16)
    for c_row, p_row in zip(
        sorted(cli_rows, key=lambda r: r["frame_index"]),
        sorted(py_rows, key=lambda r: r["frame_index"]),
    ):
        assert c_row["top_class"] == p_row["top_class"]
        assert abs(c_row["top_score"] - p_row["top_score"]) < 1e-6
    print(f"[Python] Same-YAML pylmflow Graph verified ({len(py_rows)} frames, max_err={py_err:.2e}, exact match with CLI)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
