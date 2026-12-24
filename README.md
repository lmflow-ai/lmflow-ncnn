# lmflow-ncnn

[![Release](https://img.shields.io/github/v/release/lmflow-ai/lmflow-ncnn?style=flat-square&color=14b8a6)](https://github.com/lmflow-ai/lmflow-ncnn/releases)
[![CI](https://github.com/lmflow-ai/lmflow-ncnn/actions/workflows/ci.yml/badge.svg)](https://github.com/lmflow-ai/lmflow-ncnn/actions/workflows/ci.yml)
[![ABI](https://img.shields.io/badge/ABI-Core%20v6%20%C2%B7%20Plugin%20v3-0f172a?style=flat-square)](https://github.com/lmflow-ai/lmflow/blob/main/docs/kernel-plugins.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)

Out-of-tree **Plugin ABI v3** edge & mobile inference plugin for [LMFlow](https://github.com/lmflow-ai/lmflow) wrapping [Tencent NCNN](https://github.com/Tencent/ncnn) — a lightweight ARM/embedded/Android counterpart to [`lmflow-onnx`](https://github.com/lmflow-ai/lmflow-onnx).

Zero changes to **Core ABI v6** or **Plugin ABI v3**: builds cleanly against prebuilt LMFlow `v0.7.0+` SDK tarballs (`linux-x86_64`, `macos-arm64`, `linux-aarch64`, and `android-arm64`) as both:
- **Dynamic plugin (`liblmflow_ncnn.{so,dylib,dll}`)** via `lmflow_add_plugin()` for desktop / edge Linux CLI (`LMFLOW_KERNEL_PATH`) and Python (`lmflow.load_plugin()`).
- **Static library (`liblmflow_ncnn_static.a`)** via `#include <lmflow_ncnn/register.hpp>` for Android (`arm64-v8a`), iOS, and embedded binaries with no `dlopen`.

## Kernels & Static Contracts

Verified via `LMFLOW_KERNEL_PATH=build lmflow kernels --json --contracts`:

| Kernel | Inputs | Outputs | Purpose |
| --- | --- | --- | --- |
| `NcnnInfer` | `0: any` (`Buffer` or `LMFlowGpuBuffer` `lmflow.gpu.Buffer`, `F32` `[W]` / `[H,W]` / `[C,H,W]` / `[1,C,H,W]`) | `0: Buffer` (`F32`) | Loads NCNN `.param`/`.bin` once in `Initialize`, creates thread-safe `ncnn::Extractor` per `Process` (`max_in_flight > 1`), zero-copy `ncnn::Mat` / `LMFlowGpuBuffer` (`VK_EXT_external_memory_host` or mapped view) input, optional Vulkan compute with CPU fallback, preserves resident weights across `Graph::reset()`. |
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
| `use_cooperative_matrix` | bool | `false` | Enable Vulkan `VK_KHR_cooperative_matrix` shaders (disabled by default for mobile Vulkan driver portability; some mobile ARM Mali Vulkan LLVM backends abort on NCNN cooperative-matrix SPIR-V) |
| `use_subgroup_ops` | bool | `true` | Enable Vulkan subgroup ops in NCNN compute shaders |
| `light_mode` | bool | `true` | Enable NCNN `Extractor` intermediate buffer recycling |
| `keep_batch_dim` | bool | `false` | Preserve leading batch `1` dim on output when input is 4D |

### Output Metadata & Counters
- Metadata on emitted `Buffer`: `ncnn.backend` (`"cpu"` / `"vulkan"`), `ncnn.input_source` (`"cpu_buffer"` / `"gpu_vk_ext_host"` / `"gpu_host_map"`), `ncnn.infer_ms`, `ncnn.model_loads`, `ncnn.input_blob`, `ncnn.output_blob`, plus pass-through `frame_index`.
- Graph counters: `ncnn.model_loads` (1 on initial load, **0 on `Graph::reset()` re-runs**), `ncnn.inferences`, `ncnn.gpu_vk_ext_host_zero_copy`, `ncnn.gpu_host_map_view`, `ncnn.source_frames`, `ncnn.classified`.
- Cross-plugin zero-copy `LMFlowGpuBuffer` (`lmflow.gpu.Buffer`) support compiles automatically when built against an LMFlow SDK that ships `<lmflow/gpu_buffer.hpp>` (`v0.8.x+`), while remaining source-compatible with `v0.7.0`/`v0.8.0` SDKs.

## Prebuilt Releases & Quick Install

Prebuilt SHA-256 verified bundles are published on [GitHub Releases](https://github.com/lmflow-ai/lmflow-ncnn/releases) for **4 desktop/edge targets + Android `arm64-v8a`**:

| Target | Artifact | Format |
| --- | --- | --- |
| `linux-x86_64` | `lmflow-ncnn-<tag>-linux-x86_64.tar.gz` | Shared plugin (`liblmflow_ncnn.so`) |
| `linux-aarch64` | `lmflow-ncnn-<tag>-linux-aarch64.tar.gz` | Shared plugin (`liblmflow_ncnn.so`) |
| `macos-arm64` | `lmflow-ncnn-<tag>-macos-arm64.tar.gz` | Shared plugin (`liblmflow_ncnn.dylib`) |
| `windows-x86_64` | `lmflow-ncnn-<tag>-windows-x86_64.zip` | Shared plugin (`lmflow_ncnn.dll`) |
| `android-arm64` | `lmflow-ncnn-<tag>-android-arm64.tar.gz` | Static library (`liblmflow_ncnn_static.a`) |

```bash
lmflow plugin install lmflow-ncnn
lmflow kernels --json --contracts | grep NcnnInfer
```

## Build from Source (Prebuilt LMFlow SDK + Prebuilt NCNN)

```bash
# 1. Download prebuilt LMFlow v0.9.0 SDK (linux-x86_64; or run install.sh)
mkdir -p .cache/lmflow-sdk .cache/ncnn
curl -fsSL https://github.com/lmflow-ai/lmflow/releases/download/v0.9.0/lmflow-v0.9.0-linux-x86_64.tar.gz \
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

> **NDK libc++ ABI note**: Prebuilt Tencent `ncnn-20261020-android-vulkan.zip` archives link `libglslang.a` built with NDK r28+/r29 libc++ (`std::__ndk1::__hash_memory`). When targeting NDK r27c, build NCNN from `ncnn-20261020-full-source.zip` with the same NDK toolchain (`-DNCNN_VULKAN=ON -DNCNN_DISABLE_RTTI=OFF -DNCNN_DISABLE_EXCEPTION=OFF`).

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

### Physical Android `arm64-v8a` Benchmark (8-Core ARMv9 + ARM Mali Mobile GPU)

Measured on a physical Android `arm64-v8a` mobile device (8-core ARMv9 CPU `4x2.6 GHz + 4x2.0 GHz`, ARM Mali unified-memory GPU with Vulkan compute) linking prebuilt `lmflow-v0.7.0-android-arm64` + NCNN `20261020` (Vulkan enabled, compiled with NDK r27c `c++_static`):

- `ncnn_plugin_test`: **ALL PASSED** on-device — 3D/4D parity (`max_abs_err = 7.15e-07`), Vulkan hardware GPU auto-selection, and `Graph::reset()` resident weight reuse (`run1 loads=1`, `run2 loads=0`).
- Numerical parity across all backends on both models: identical Top-1 class; `vk_fp32 max_abs_diff <= 6.7e-08`, `vk_fp16 max_abs_diff <= 1.0e-04` vs CPU FP32.

| Workload | Backend / Config | Frames | Wall Time (ms) | Throughput (FPS) | Avg `infer_ms` | Max Abs Diff vs CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Edge ConvNet `128x128` | CPU 1 thread | 80 | 164.39 | 486.6 | 1.96 | 0 |
| Edge ConvNet `128x128` | CPU 4 threads | 80 | 62.63 | **1277.3** | 0.72 | 0 |
| Edge ConvNet `128x128` | Mobile Vulkan FP16 | 80 | 749.13 | 106.8 | 8.93 | `1.02e-04` |
| Edge ConvNet `224x224` | CPU 4 threads | 40 | 108.19 | **369.7** | 2.60 | 0 |
| Edge ConvNet `224x224` | Mobile Vulkan FP16 | 40 | 634.77 | 63.0 | 15.65 | `4.27e-05` |
| Heavy 6-Conv (~1.3 GFLOPs, 6.8 MB) `224x224` | CPU 1 thread | 40 | 1955.16 | 20.5 | 48.67 | 0 |
| Heavy 6-Conv (~1.3 GFLOPs, 6.8 MB) `224x224` | CPU 4 threads | 40 | 722.01 | **55.4** | 17.88 | 0 |
| Heavy 6-Conv (~1.3 GFLOPs, 6.8 MB) `224x224` | Mobile Vulkan FP32 | 40 | 2112.71 | 18.9 | 51.75 | `7.45e-09` |
| Heavy 6-Conv (~1.3 GFLOPs, 6.8 MB) `224x224` | Mobile Vulkan FP16 | 40 | **1436.39** | **27.9** (1.36x CPU-1T, 1.47x VK-FP32) | 34.71 | `3.08e-05` |

> Tiny sub-millisecond models are dispatch-latency bound on mobile Vulkan (prefer CPU `num_threads: 4`); once compute density reaches ~1+ GFLOPs (`224x224`), mobile Vulkan FP16 outperforms single-core CPU by **1.36x** and Vulkan FP32 by **1.47x** while offloading CPU cores for audio/post-processing nodes.

## Android Flagship Demo: Real-Time YOLOv8n Vision App

See [`examples/android/yolov8_ncnn/`](examples/android/yolov8_ncnn/README.md) for a complete, self-contained Android (`arm64-v8a`) CameraX object detection application combining zero-copy `ImageProxy` ingress, timestamp-synchronized LMFlow DAG fan-out/join, the unmodified `NcnnInfer` kernel running **YOLOv8n** (COCO 80 classes), live **CPU 4T ↔ Vulkan FP16** switching, **320px ↔ 640px** resolution switching, and warm `Graph::reset()` weight reuse.

```bash
cd examples/android/yolov8_ncnn
./gradlew assembleDebug
adb install -r -g app/build/outputs/apk/debug/app-debug.apk
```

Measured end-to-end on a physical Android `arm64-v8a` device (Adreno 840 Vulkan GPU, cold launch 197 ms, zero frame drops):
- **CPU 4T (FP16) · `256x320`**: `29.4 FPS` (`Infer 8.7–10.0 ms`)
- **Vulkan FP16 · `256x320`**: `29.9 FPS` (`Infer 9.2 ms`)
- **Vulkan FP16 · `480x640`**: `29.5 FPS` (`Infer 17.1 ms`, ~21% faster than CPU 4T at `640px`)
- **CPU 4T (FP16) · `480x640`**: `30.0 FPS` (`Infer 20.9–21.9 ms`)

## License

Apache-2.0 — see [LICENSE](LICENSE).
