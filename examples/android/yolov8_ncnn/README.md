# LMFlow + NCNN Real-Time YOLOv8n Android Vision App

Self-contained Android (`arm64-v8a`) camera object detection demo powered by **LMFlow v0.7.0** and the unmodified `NcnnInfer` kernel from `lmflow-ncnn` running **YOLOv8n** (COCO 80 classes) with live **CPU 4T ↔ Vulkan FP16 GPU** backend switching.

## Pipeline Architecture

Defined declaratively in [`app/src/main/assets/yolo_pipeline.yaml`](app/src/main/assets/yolo_pipeline.yaml):

```text
CameraX RGBA_8888 (zero-copy DirectByteBuffer + ImageProxy lease)
  └─► preprocess (YoloPreprocessKernel: rotation + mirror + bilinear letterbox -> [3, H, W] F32)
        ├──► input_tensor ──► infer (lmflow-ncnn NcnnInfer: CPU 4T or Vulkan FP16) ──► raw_output ──┐
        └──► frame_meta (upright dimensions & letterbox scale/pad) ─────────────────────────────────┴─► postprocess (YoloDecodeKernel: DFL + NMS)
                                                                                                         │
                                                                                                         ▼
                                                                                                  detections_json (bounded LATEST poller -> Canvas overlay)
```

### What This Demo Showcases
- **Zero-copy camera ingress**: CameraX `ImageProxy` RGBA buffers are adopted via `lmflow_packet_adopt_buffer()` and released automatically on worker completion via an external release callback (`Leases` stays `0–1` with zero frame leaks).
- **Timestamp-synchronized LMFlow DAG fan-out / join**: `preprocess` fans out `input_tensor` and `frame_meta` at the exact same timestamp; `postprocess` joins `raw_output` from the unmodified `NcnnInfer` kernel with `frame_meta` with zero global mutable state.
- **Live backend & resolution switching**: toggle **CPU 4T (FP16)** vs **Vulkan FP16 GPU** and **320px** vs **640px** on the fly.
- **Warm `Graph::reset()` weight reuse**: tapping **Graph Reset** pauses and resets the LMFlow graph (`Session #` increments) while keeping NCNN model weights resident (`loads=1`).

## Build & Install

Requirements: JDK 17, Android SDK (API 35 + Build-Tools 35.0.0 + CMake 3.22.1), and Android NDK (r27+).

```bash
cd examples/android/yolov8_ncnn
./gradlew assembleDebug
adb install -r -g app/build/outputs/apk/debug/app-debug.apk
```

On first build, Gradle automatically downloads and SHA-256 verifies:
1. Prebuilt **LMFlow `v0.7.0`** `android-arm64` SDK tarball
2. Prebuilt **Tencent NCNN `20261020`** `android-vulkan` SDK archive
3. Pinned **YOLOv8n NCNN** weights (`yolov8n.ncnn.param` + `yolov8n.ncnn.bin`)

### Offline / Custom Overrides

```bash
./gradlew assembleDebug \
  -PlmflowSdkDir=/path/to/lmflow-v0.7.0-android-arm64 \
  -PncnnSdkDir=/path/to/ncnn-20261020-android-vulkan/arm64-v8a \
  -Pyolov8ModelDir=/path/to/yolov8_model_dir \
  -PlmflowNdkVersion=27.2.12479018
```

## Real-Device Verification (`arm64-v8a` + Adreno 840 Vulkan GPU)

Measured end-to-end on a physical Android `arm64-v8a` device (cold launch **197 ms**, zero errors, `Drops: in=0 pol=0`):

| Mode | Padded Input | Camera / Detection FPS | `NcnnInfer` (ms) | Pre / Post (ms) |
| --- | --- | --- | ---: | --- |
| CPU 4T (FP16) · `320px` | `256x320` | `29.4 / 29.4 FPS` | **8.7–10.0** | `1.6 / 0.24` |
| Vulkan FP16 (Adreno 840) · `320px` | `256x320` | `31.9 / 29.9 FPS` | **9.2** | `2.7 / 0.53` |
| Vulkan FP16 (Adreno 840) · `640px` | `480x640` | `29.5 / 29.5 FPS` | **17.1** | `8.8 / 1.85` |
| CPU 4T (FP16) · `640px` | `480x640` | `29.7 / 30.0 FPS` | **20.9–21.9** | `3.4 / 0.76` |

## Model Weights Notice

The default YOLOv8n NCNN model files (`yolov8n.ncnn.param` and `yolov8n.ncnn.bin`) are **not** committed to this Apache-2.0 repository; they are downloaded on demand at build time from the pinned commit of [`nihui/ncnn-android-yolov8`](https://github.com/nihui/ncnn-android-yolov8) (converted from Ultralytics YOLOv8, AGPL-3.0). Pass `-Pyolov8ModelDir=...` to substitute your own YOLOv8 NCNN model weights.
