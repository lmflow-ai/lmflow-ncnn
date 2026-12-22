# lmflow-ncnn

Out-of-tree **Plugin ABI v3** edge & mobile inference plugin for [LMFlow](https://github.com/lmflow-ai/lmflow) wrapping [Tencent NCNN](https://github.com/Tencent/ncnn) — a lightweight ARM/embedded/Android counterpart to [`lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx).

Zero changes to **Core ABI v6** or **Plugin ABI v3**: builds cleanly against prebuilt LMFlow `v0.7.0+` SDK tarballs (`linux-x86_64`, `macos-arm64`, `linux-aarch64`, and `android-arm64`) as both:
- **Dynamic plugin (`liblmflow_ncnn.{so,dylib,dll}`)** via `lmflow_add_plugin()` for desktop / edge Linux CLI (`LMFLOW_KERNEL_PATH`) and Python (`lmflow.load_plugin()`).
- **Static library (`liblmflow_ncnn_static.a`)** via `#include <lmflow_ncnn/register.hpp>` for Android (`arm64-v8a`), iOS, and embedded binaries with no `dlopen`.

## Kernels & Static Contracts

Verified via `LMFLOW_KERNEL_PATH=build lmflow kernels --json --contracts`:

| Kernel | Inputs | Outputs | Purpose |
| --- | --- | --- | --- |
| `NcnnInfer` | `0: Buffer` (`F32`, `[W]` / `[H,W]` / `[C,H,W]` / `[1,C,H,W]`) | `0: Buffer` (`F32`) | Loads NCNN `.param`/`.bin` once in `Initialize`, creates thread-safe `ncnn::Extractor` per `Process` (`max_in_flight > 1`), zero-copy `ncnn::Mat` input view, optional Vulkan compute with CPU fallback, preserves resident weights across `Graph::reset()`. |
| `SyntheticTensorSource` | *(source)* | `0: Buffer` (`F32`) | Deterministic synthetic CHW/NCHW tensor generator matching `python/run_prototype.py` bit-for-bit for smoke tests and benchmarks. |
| `TopKClassify` | `0: Buffer` (`F32`) | `0: Str` | Argmax + score/sum/L2 postprocessor emitting JSON records (and optional JSONL file output). |

### `NcnnInfer` Options

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `param_path` | string | *(required)* | Path to NCNN `.param` graph definition |
| `bin_path` | string | *(required)* | Path to NCNN `.bin` weights |
| `input_name` | string | `"in0"` | NCNN input blob name |
| `output_name` | string | `"out0"` | NCNN output blob name |
| `num_threads` | int | `2` | Intra-op NCNN threads (`1..256`) |
| `use_vulkan` | bool | `false` | Enable NCNN Vulkan compute when built with `NCNN_VULKAN` |
| `vulkan_fallback_cpu` | bool | `false` | Fall back to CPU if `use_vulkan: true` finds no Vulkan GPU |
| `use_fp16_storage` | bool | `false` | Enable NCNN FP16 packed/storage/arithmetic execution |
| `light_mode` | bool | `true` | Enable NCNN `Extractor` intermediate buffer recycling |
| `keep_batch_dim` | bool | `false` | Preserve leading batch `1` dim on output when input is 4D |

### Output Metadata & Counters
- Metadata on emitted `Buffer`: `ncnn.backend` (`"cpu"` / `"vulkan"`), `ncnn.infer_ms`, `ncnn.model_loads`, `ncnn.input_blob`, `ncnn.output_blob`, plus pass-through `frame_index`.
- Graph counters: `ncnn.model_loads` (1 on initial load, **0 on `Graph::reset()` re-runs**), `ncnn.inferences`, `ncnn.source_frames`, `ncnn.classified`.

## Quick Start (Prebuilt LMFlow SDK + Prebuilt NCNN)

```bash
# 1. Download prebuilt LMFlow v0.7.0 SDK (linux-x86_64)
mkdir -p .cache/lmflow-sdk .cache/ncnn
curl -fsSL https://github.com/lmflow-ai/lmflow/releases/download/v0.7.0/lmflow-v0.7.0-linux-x86_64.tar.gz \
  | tar -xz -C .cache/lmflow-sdk --strip-components=1

# 2. Download prebuilt NCNN (Ubuntu 24.04; on macOS use `brew install ncnn`)
curl -fsSL -o /tmp/ncnn.zip \
  https://github.com/Tencent/ncnn/releases/download/20261020/ncnn-20261020-ubuntu-2404.zip
unzip -q /tmp/ncnn.zip -d /tmp/ncnn-ext && mv /tmp/ncnn-ext/ncnn-20261020-ubuntu-2404/* .cache/ncnn/

# 3. Configure, build (-Wall -Wextra -Werror), and run CTests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/.cache/lmflow-sdk;$PWD/.cache/ncnn"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Static Cross-Compile for Android (`arm64-v8a`)

```bash
cmake -S . -B build-android-arm64 \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_CPP_FEATURES="rtti exceptions" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_FIND_ROOT_PATH="$PWD/.cache/lmflow-android;$PWD/.cache/ncnn-android" \
  -DLMFLOW_NCNN_BUILD_SHARED_PLUGIN=OFF -DLMFLOW_NCNN_BUILD_STATIC=ON -DLMFLOW_NCNN_BUILD_TESTS=OFF
cmake --build build-android-arm64 --parallel
```

Then link `lmflow_ncnn_static` into your Android JNI library and call `lmflow_ncnn::RegisterAllKernels()` (or let static constructors register the kernels automatically).

## Same-YAML Python Prototype -> Native CLI Workflow

Run the exact same [`pipelines/edge_classify.yaml`](pipelines/edge_classify.yaml) with zero edits via both `pylmflow` (`lmflow.load_plugin()` + `lmflow.Graph.from_yaml()`) and the native `lmflow` CLI:

```bash
pip install pylmflow>=0.7.0
python3 python/run_prototype.py \
  --cli .cache/lmflow-sdk/bin/lmflow \
  --plugin-dir build
```

Verified live against `pylmflow 0.7.0` and `lmflow 0.7.0` CLI: exact 8/8 frame class & score parity (`max_err = 5.30e-07` vs analytical FP64 reference).

## Reproducible `--trace` Benchmark

Measured on `linux-x86_64` with `benchmarks/run_benchmark.py --num-frames 128 --size 224` (synthetic 2-layer `edge_convnet` `Conv3x3->ReLU->Pool->Conv3x3->ReLU->GlobalAvgPool->FC`, 128 frames @ `224x224`, `lmflow 0.7.0`, NCNN `20261020`, `ncnn.model_loads = 1`):

```bash
python3 benchmarks/run_benchmark.py \
  --cli .cache/lmflow-sdk/bin/lmflow \
  --plugin-dir build \
  --num-frames 128 --size 224
```

| Config (`exec_threads x ncnn_threads`, `max_in_flight`) | Wall Time (ms) | Throughput (FPS) | `ncnn_infer` p50 (ms) | `ncnn_infer` p95 (ms) | Peak RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `serial_1x1` (`1 x 1`, `max_in_flight=1`) | 326.27 | 392.3 | 2.158 | 2.803 | 65.5 |
| `serial_1x4` (`1 x 4`, `max_in_flight=1`) | 287.06 | 445.9 | 1.964 | 2.292 | 66.4 |
| `parallel_4x1` (`4 x 1`, `max_in_flight=4`) | 181.89 | **703.7** (1.79x) | 4.108 | 6.661 | 114.2 |

## License

Apache-2.0 — see [LICENSE](LICENSE).
