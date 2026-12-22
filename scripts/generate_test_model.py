#!/usr/bin/env python3
"""Generate deterministic synthetic NCNN (.param + .bin) ConvNet fixtures
and compute analytical float32 reference outputs with zero third-party deps.

Presets:
  tiny: 3 -> 4 (3x3 conv, pad=1, bias) -> ReLU -> GlobalAvgPool -> FC (4 -> 4)
        Model weights < 600 bytes; exact analytical reference for unit/CI tests.
  edge: 3 -> 32 (3x3 s2) -> ReLU -> 32 -> 64 (3x3 s2) -> ReLU ->
        64 -> 64 (3x3 s2) -> ReLU -> GlobalAvgPool -> FC (64 -> 10)
        Realistic edge vision ConvNet for 128x128 latency/throughput benchmarks.
"""

import argparse
import os
import struct
import sys


def _det_weight(seed: int, scale: float) -> float:
    x = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    u = (x / 1073741823.5) - 1.0
    return float(struct.unpack("<f", struct.pack("<f", u * scale))[0])


def tiny_weights():
    conv_w = []
    for oc in range(4):
        for ic in range(3):
            for ky in range(3):
                for kx in range(3):
                    if ic == (oc % 3):
                        val = 0.5 if (ky == 1 and kx == 1) else (0.125 if (ky == 1 or kx == 1) else 0.0)
                    elif oc == 3:
                        val = 0.25 if (ky == 1 and kx == 1) else 0.0
                    else:
                        val = -0.0625 if (ky == 1 and kx == 1) else 0.0
                    conv_w.append(val)
    conv_b = [0.05, 0.02, -0.01, 0.03]
    fc_w = [
        1.5, -0.4, -0.3, 0.2,
        -0.3, 1.6, -0.4, 0.1,
        -0.4, -0.2, 1.7, 0.15,
        -0.2, -0.2, -0.2, 1.2,
    ]
    fc_b = [0.1, -0.05, 0.02, 0.0]
    return conv_w, conv_b, fc_w, fc_b


def write_tiny_model(out_dir: str, stem: str = "tiny_conv_classifier"):
    os.makedirs(out_dir, exist_ok=True)
    conv_w, conv_b, fc_w, fc_b = tiny_weights()
    param_path = os.path.join(out_dir, f"{stem}.param")
    bin_path = os.path.join(out_dir, f"{stem}.bin")
    param_txt = (
        "7767517\n"
        "5 5\n"
        "Input            in0                      0 1 in0\n"
        "Convolution      conv1                    1 1 in0 conv1 0=4 1=3 2=1 3=1 4=1 5=1 6=108\n"
        "ReLU             relu1                    1 1 conv1 relu1\n"
        "Pooling          pool1                    1 1 relu1 pool1 0=1 4=1\n"
        "InnerProduct     fc1                      1 1 pool1 out0 0=4 1=1 2=16\n"
    )
    with open(param_path, "w", encoding="utf-8") as f:
        f.write(param_txt)
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<I", 0))
        f.write(struct.pack(f"<{len(conv_w)}f", *conv_w))
        f.write(struct.pack(f"<{len(conv_b)}f", *conv_b))
        f.write(struct.pack("<I", 0))
        f.write(struct.pack(f"<{len(fc_w)}f", *fc_w))
        f.write(struct.pack(f"<{len(fc_b)}f", *fc_b))
    return param_path, bin_path


def write_edge_model(out_dir: str, stem: str = "edge_convnet"):
    os.makedirs(out_dir, exist_ok=True)
    param_path = os.path.join(out_dir, f"{stem}.param")
    bin_path = os.path.join(out_dir, f"{stem}.bin")
    w1_n = 32 * 3 * 3 * 3
    w2_n = 64 * 32 * 3 * 3
    w3_n = 64 * 64 * 3 * 3
    fc_n = 10 * 64
    param_txt = (
        "7767517\n"
        "9 9\n"
        "Input            in0                      0 1 in0\n"
        f"Convolution      conv1                    1 1 in0 conv1 0=32 1=3 2=1 3=2 4=1 5=1 6={w1_n}\n"
        "ReLU             relu1                    1 1 conv1 relu1\n"
        f"Convolution      conv2                    1 1 relu1 conv2 0=64 1=3 2=1 3=2 4=1 5=1 6={w2_n}\n"
        "ReLU             relu2                    1 1 conv2 relu2\n"
        f"Convolution      conv3                    1 1 relu2 conv3 0=64 1=3 2=1 3=2 4=1 5=1 6={w3_n}\n"
        "ReLU             relu3                    1 1 conv3 relu3\n"
        "Pooling          pool1                    1 1 relu3 pool1 0=1 4=1\n"
        f"InnerProduct     fc1                      1 1 pool1 out0 0=10 1=1 2={fc_n}\n"
    )
    with open(param_path, "w", encoding="utf-8") as f:
        f.write(param_txt)
    seed = 42
    with open(bin_path, "wb") as f:
        for count, b_count, scale in [(w1_n, 32, 0.25), (w2_n, 64, 0.08), (w3_n, 64, 0.05), (fc_n, 10, 0.15)]:
            f.write(struct.pack("<I", 0))
            ws = []
            for _ in range(count):
                seed += 1
                ws.append(_det_weight(seed, scale))
            bs = []
            for _ in range(b_count):
                seed += 1
                bs.append(_det_weight(seed, 0.05))
            f.write(struct.pack(f"<{count}f", *ws))
            f.write(struct.pack(f"<{b_count}f", *bs))
    return param_path, bin_path


def make_synthetic_frame(frame_idx: int, channels: int = 3, height: int = 16, width: int = 16):
    inv_h = 1.0 / float(height)
    inv_w = 1.0 / float(width)
    phase = float(frame_idx % 4)
    out = [0.0] * (channels * height * width)
    for c in range(channels):
        c_bias = 1.0 if c == (frame_idx % channels) else 0.15
        for y in range(height):
            for x in range(width):
                idx = (c * height + y) * width + x
                gx = float(x) * inv_w
                gy = float(y) * inv_h
                out[idx] = c_bias * (0.25 + 0.5 * gx + 0.25 * gy) + 0.05 * phase
    return out


def tiny_reference_forward(tensor_chw, height: int, width: int):
    conv_w, conv_b, fc_w, fc_b = tiny_weights()
    pooled = [0.0] * 4
    hw = float(height * width)
    for oc in range(4):
        acc_pool = 0.0
        for y in range(height):
            for x in range(width):
                s = conv_b[oc]
                for ic in range(3):
                    w_base = (oc * 3 + ic) * 9
                    for ky in range(3):
                        iy = y + ky - 1
                        if iy < 0 or iy >= height:
                            continue
                        for kx in range(3):
                            ix = x + kx - 1
                            if ix < 0 or ix >= width:
                                continue
                            s += conv_w[w_base + ky * 3 + kx] * tensor_chw[(ic * height + iy) * width + ix]
                if s > 0.0:
                    acc_pool += s
        pooled[oc] = acc_pool / hw
    logits = []
    for o in range(4):
        v = fc_b[o]
        for i in range(4):
            v += fc_w[o * 4 + i] * pooled[i]
        logits.append(v)
    return logits


def main():
    p = argparse.ArgumentParser(description="Generate synthetic NCNN test/benchmark models")
    p.add_argument("--preset", choices=["tiny", "edge", "all"], default="tiny")
    p.add_argument("--out-dir", default="models")
    args = p.parse_args()
    if args.preset in ("tiny", "all"):
        pp, bp = write_tiny_model(args.out_dir)
        print(f"Generated tiny model: {pp} ({os.path.getsize(pp)} B), {bp} ({os.path.getsize(bp)} B)")
    if args.preset in ("edge", "all"):
        pp, bp = write_edge_model(args.out_dir)
        print(f"Generated edge model: {pp} ({os.path.getsize(pp)} B), {bp} ({os.path.getsize(bp)} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
