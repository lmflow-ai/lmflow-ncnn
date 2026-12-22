#include "yolo_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

// Reuse the exact unmodified lmflow-ncnn inference kernel.
#include "ncnn_infer.hpp"

namespace lmflow_yolov8 {

namespace {

constexpr int kNumClasses = 80;
constexpr int kRegMax = 16;
constexpr int kRowWidth = kRegMax * 4 + kNumClasses;  // 144
constexpr float kPadValue = 114.0f / 255.0f;

constexpr const char* kCocoClasses[kNumClasses] = {
    "person",        "bicycle",       "car",           "motorcycle",
    "airplane",      "bus",           "train",         "truck",
    "boat",          "traffic light", "fire hydrant",  "stop sign",
    "parking meter", "bench",         "bird",          "cat",
    "dog",           "horse",         "sheep",         "cow",
    "elephant",      "bear",          "zebra",         "giraffe",
    "backpack",      "umbrella",      "handbag",       "tie",
    "suitcase",      "frisbee",       "skis",          "snowboard",
    "sports ball",   "kite",          "baseball bat",  "baseball glove",
    "skateboard",    "surfboard",     "tennis racket", "bottle",
    "wine glass",    "cup",           "fork",          "knife",
    "spoon",         "bowl",          "banana",        "apple",
    "sandwich",      "orange",        "broccoli",      "carrot",
    "hot dog",       "pizza",         "donut",         "cake",
    "chair",         "couch",         "potted plant",  "bed",
    "dining table",  "toilet",        "tv",            "laptop",
    "mouse",         "remote",        "keyboard",      "cell phone",
    "microwave",     "oven",          "toaster",       "sink",
    "refrigerator",  "book",          "clock",         "vase",
    "scissors",      "teddy bear",    "hair drier",    "toothbrush",
};

inline void UprightToRaw(
    int ux, int uy, int upright_w, int src_w, int src_h,
    int rot_deg, bool mirror_h, int* sx, int* sy) {
  const int mx = mirror_h ? (upright_w - 1 - ux) : ux;
  switch (rot_deg) {
    case 90:
      *sx = uy;
      *sy = src_h - 1 - mx;
      break;
    case 180:
      *sx = src_w - 1 - mx;
      *sy = src_h - 1 - uy;
      break;
    case 270:
      *sx = src_w - 1 - uy;
      *sy = mx;
      break;
    default:
      *sx = mx;
      *sy = uy;
      break;
  }
}

struct Detection {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  float score = 0.0f;
  int class_id = 0;
};

inline float ComputeIoU(const Detection& a, const Detection& b) {
  const float xx0 = std::max(a.x0, b.x0);
  const float yy0 = std::max(a.y0, b.y0);
  const float xx1 = std::min(a.x1, b.x1);
  const float yy1 = std::min(a.y1, b.y1);
  const float w = std::max(0.0f, xx1 - xx0);
  const float h = std::max(0.0f, yy1 - yy0);
  const float inter = w * h;
  const float area_a = std::max(0.0f, a.x1 - a.x0) * std::max(0.0f, a.y1 - a.y0);
  const float area_b = std::max(0.0f, b.x1 - b.x0) * std::max(0.0f, b.y1 - b.y0);
  const float denom = area_a + area_b - inter;
  return denom > 1e-6f ? (inter / denom) : 0.0f;
}

// Converts a zero-copy CameraX RGBA_8888 ImageProxy buffer directly into an upright
// letterbox-padded [3, pad_h, pad_w] float32 RGB CHW tensor in [0, 1] for YOLOv8n.
class YoloPreprocessKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(1, LMFLOW_TYPE_STR);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    int64_t ts = cc.OptionI64("target_size", 320);
    ts = std::clamp<int64_t>(ts, 160, 640);
    target_size_ = static_cast<int>(((ts + 31) / 32) * 32);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const auto t0 = std::chrono::steady_clock::now();

    lmflow::Packet pkt = cc.Input(0);
    if (pkt.IsEmpty()) return lmflow::Status::Ok();

    LMFlowBuffer src{};
    if (!pkt.AsBuffer(&src) || src.device != LMFLOW_DEVICE_CPU ||
        src.dtype != LMFLOW_DTYPE_U8 || src.ndim != 3 || src.shape[2] < 3 ||
        src.data == nullptr) {
      return cc.Fail("YoloPreprocessKernel expects CPU U8 [H, W, 3+] RGBA buffer");
    }

    const int src_h = static_cast<int>(src.shape[0]);
    const int src_w = static_cast<int>(src.shape[1]);
    const int64_t row_stride = src.strides[0];
    const int64_t pix_stride = src.strides[1];
    if (src_w <= 0 || src_h <= 0 || row_stride < src_w * pix_stride || pix_stride < 3) {
      return cc.Fail("YoloPreprocessKernel received invalid source buffer layout");
    }

    int64_t rot_raw = 0;
    pkt.Metadata("rotation_deg", &rot_raw);
    const int rot_deg = static_cast<int>(((rot_raw % 360) + 360) % 360);

    int64_t mirror_raw = 0;
    pkt.Metadata("mirror_h", &mirror_raw);
    const bool mirror_h = (mirror_raw != 0);

    const bool swap_wh = (rot_deg == 90 || rot_deg == 270);
    const int upright_w = swap_wh ? src_h : src_w;
    const int upright_h = swap_wh ? src_w : src_h;

    float scale = 1.0f;
    int new_w = upright_w;
    int new_h = upright_h;
    if (upright_w > upright_h) {
      scale = static_cast<float>(target_size_) / static_cast<float>(upright_w);
      new_w = target_size_;
      new_h = std::max(1, static_cast<int>(std::lround(static_cast<float>(upright_h) * scale)));
    } else {
      scale = static_cast<float>(target_size_) / static_cast<float>(upright_h);
      new_h = target_size_;
      new_w = std::max(1, static_cast<int>(std::lround(static_cast<float>(upright_w) * scale)));
    }

    const int pad_w = ((new_w + 31) / 32) * 32;
    const int pad_h = ((new_h + 31) / 32) * 32;
    const int pad_left = (pad_w - new_w) / 2;
    const int pad_top = (pad_h - new_h) / 2;

    const int64_t out_shape[3] = {3, pad_h, pad_w};
    LMFlowBuffer out_buf{};
    lmflow::Packet tensor_pkt = lmflow::Packet::NewBufferUninitialized(
        3, out_shape, LMFLOW_DTYPE_F32, &out_buf);
    if (tensor_pkt.IsEmpty() || out_buf.data == nullptr) {
      return cc.Fail("YoloPreprocessKernel failed to allocate CHW F32 tensor");
    }

    const size_t plane = static_cast<size_t>(pad_h) * static_cast<size_t>(pad_w);
    auto* dst = static_cast<float*>(out_buf.data);
    std::fill(dst, dst + 3 * plane, kPadValue);

    float* plane_r = dst;
    float* plane_g = dst + plane;
    float* plane_b = dst + 2 * plane;

    // Precompute horizontal bilinear coordinates in upright image space.
    ux0_.resize(static_cast<size_t>(new_w));
    ux1_.resize(static_cast<size_t>(new_w));
    wx_.resize(static_cast<size_t>(new_w));
    const float inv_scale = 1.0f / scale;
    const float max_ux = static_cast<float>(upright_w - 1);
    const float max_uy = static_cast<float>(upright_h - 1);

    for (int ox = 0; ox < new_w; ++ox) {
      float fx = (static_cast<float>(ox) + 0.5f) * inv_scale - 0.5f;
      fx = std::clamp(fx, 0.0f, max_ux);
      const int x0 = static_cast<int>(fx);
      ux0_[static_cast<size_t>(ox)] = x0;
      ux1_[static_cast<size_t>(ox)] = std::min(x0 + 1, upright_w - 1);
      wx_[static_cast<size_t>(ox)] = fx - static_cast<float>(x0);
    }

    const auto* base = static_cast<const uint8_t*>(src.data);
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int oy = 0; oy < new_h; ++oy) {
      float fy = (static_cast<float>(oy) + 0.5f) * inv_scale - 0.5f;
      fy = std::clamp(fy, 0.0f, max_uy);
      const int uy0 = static_cast<int>(fy);
      const int uy1 = std::min(uy0 + 1, upright_h - 1);
      const float wy = fy - static_cast<float>(uy0);
      const float wy0 = (1.0f - wy) * kInv255;
      const float wy1 = wy * kInv255;

      const size_t dst_row =
          static_cast<size_t>(pad_top + oy) * static_cast<size_t>(pad_w) +
          static_cast<size_t>(pad_left);

      for (int ox = 0; ox < new_w; ++ox) {
        const int x0 = ux0_[static_cast<size_t>(ox)];
        const int x1 = ux1_[static_cast<size_t>(ox)];
        const float wx = wx_[static_cast<size_t>(ox)];
        const float w00 = (1.0f - wx) * wy0;
        const float w10 = wx * wy0;
        const float w01 = (1.0f - wx) * wy1;
        const float w11 = wx * wy1;

        int sx00, sy00, sx10, sy10, sx01, sy01, sx11, sy11;
        UprightToRaw(x0, uy0, upright_w, src_w, src_h, rot_deg, mirror_h, &sx00, &sy00);
        UprightToRaw(x1, uy0, upright_w, src_w, src_h, rot_deg, mirror_h, &sx10, &sy10);
        UprightToRaw(x0, uy1, upright_w, src_w, src_h, rot_deg, mirror_h, &sx01, &sy01);
        UprightToRaw(x1, uy1, upright_w, src_w, src_h, rot_deg, mirror_h, &sx11, &sy11);

        const uint8_t* p00 = base + static_cast<int64_t>(sy00) * row_stride +
                             static_cast<int64_t>(sx00) * pix_stride;
        const uint8_t* p10 = base + static_cast<int64_t>(sy10) * row_stride +
                             static_cast<int64_t>(sx10) * pix_stride;
        const uint8_t* p01 = base + static_cast<int64_t>(sy01) * row_stride +
                             static_cast<int64_t>(sx01) * pix_stride;
        const uint8_t* p11 = base + static_cast<int64_t>(sy11) * row_stride +
                             static_cast<int64_t>(sx11) * pix_stride;

        const size_t idx = dst_row + static_cast<size_t>(ox);
        plane_r[idx] = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
        plane_g[idx] = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
        plane_b[idx] = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const int64_t pre_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    const int64_t ts = pkt.Timestamp();
    tensor_pkt.At(ts);
    cc.Emit(0, std::move(tensor_pkt));

    char meta[256];
    std::snprintf(
        meta, sizeof(meta),
        R"JSON({"img_w":%d,"img_h":%d,"pad_w":%d,"pad_h":%d,"pad_x":%d,"pad_y":%d,"scale":%.6f,"pre_us":%lld})JSON",
        upright_w, upright_h, pad_w, pad_h, pad_left, pad_top, scale,
        static_cast<long long>(pre_us));
    cc.Emit(1, lmflow::Packet::FromStr(meta).At(ts));
    return lmflow::Status::Ok();
  }

 private:
  int target_size_ = 320;
  std::vector<int> ux0_;
  std::vector<int> ux1_;
  std::vector<float> wx_;
};

// Decodes YOLOv8n [num_anchors, 144] DFL+class logits from NcnnInfer joined with
// timestamp-matched frame_meta into normalized upright bounding boxes JSON.
class YoloDecodeKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.InputSetBuiltin(1, LMFLOW_TYPE_STR);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    score_thresh_ = static_cast<float>(
        std::clamp(cc.OptionF64("score_threshold", 0.30), 0.05, 0.95));
    nms_thresh_ = static_cast<float>(
        std::clamp(cc.OptionF64("nms_threshold", 0.45), 0.10, 0.95));
    max_detections_ = static_cast<int>(
        std::clamp<int64_t>(cc.OptionI64("max_detections", 25), 1, 100));
    logit_thresh_ = std::log(score_thresh_ / (1.0f - score_thresh_));
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    const auto t0 = std::chrono::steady_clock::now();

    lmflow::Packet raw_pkt = cc.Input(0);
    lmflow::Packet meta_pkt = cc.Input(1);
    if (raw_pkt.IsEmpty() || meta_pkt.IsEmpty()) return lmflow::Status::Ok();

    LMFlowBuffer raw{};
    if (!raw_pkt.AsBuffer(&raw) || raw.device != LMFLOW_DEVICE_CPU ||
        raw.dtype != LMFLOW_DTYPE_F32 || raw.data == nullptr) {
      return cc.Fail("YoloDecodeKernel expects CPU F32 output buffer from NcnnInfer");
    }

    int num_rows = 0;
    int row_cols = 0;
    if (raw.ndim == 2) {
      num_rows = static_cast<int>(raw.shape[0]);
      row_cols = static_cast<int>(raw.shape[1]);
    } else if (raw.ndim == 3 && raw.shape[0] == 1) {
      num_rows = static_cast<int>(raw.shape[1]);
      row_cols = static_cast<int>(raw.shape[2]);
    } else {
      return cc.Fail("YoloDecodeKernel unexpected output tensor rank");
    }
    if (row_cols != kRowWidth) {
      return cc.Fail("YoloDecodeKernel expects 144 columns (64 DFL + 80 COCO)");
    }

    const char* meta_str = nullptr;
    if (!meta_pkt.AsStr(&meta_str) || !meta_str) {
      return cc.Fail("YoloDecodeKernel expects JSON string on frame_meta input");
    }

    int img_w = 0, img_h = 0, pad_w = 0, pad_h = 0, pad_x = 0, pad_y = 0;
    float scale = 1.0f;
    long long pre_us = 0;
    if (std::sscanf(
            meta_str,
            R"({"img_w":%d,"img_h":%d,"pad_w":%d,"pad_h":%d,"pad_x":%d,"pad_y":%d,"scale":%f,"pre_us":%lld})",
            &img_w, &img_h, &pad_w, &pad_h, &pad_x, &pad_y, &scale, &pre_us) != 8 ||
        img_w <= 0 || img_h <= 0 || pad_w <= 0 || pad_h <= 0 || scale <= 0.0f) {
      return cc.Fail("YoloDecodeKernel failed to parse frame_meta JSON");
    }

    constexpr int kStrides[3] = {8, 16, 32};
    const int expected_rows =
        (pad_w / 8) * (pad_h / 8) +
        (pad_w / 16) * (pad_h / 16) +
        (pad_w / 32) * (pad_h / 32);
    if (num_rows != expected_rows) {
      return cc.Fail("YoloDecodeKernel anchor row count does not match padded dimensions");
    }

    const auto* data = static_cast<const float*>(raw.data);
    proposals_.clear();

    int row_offset = 0;
    for (int stride : kStrides) {
      const int grid_w = pad_w / stride;
      const int grid_h = pad_h / stride;
      for (int gy = 0; gy < grid_h; ++gy) {
        const float cy = (static_cast<float>(gy) + 0.5f) * static_cast<float>(stride);
        for (int gx = 0; gx < grid_w; ++gx) {
          const float* row = data + static_cast<size_t>(row_offset + gy * grid_w + gx) * kRowWidth;
          const float* scores = row + kRegMax * 4;

          int best_cls = 0;
          float best_logit = scores[0];
          for (int c = 1; c < kNumClasses; ++c) {
            if (scores[c] > best_logit) {
              best_logit = scores[c];
              best_cls = c;
            }
          }
          if (!std::isfinite(best_logit) || best_logit < logit_thresh_) continue;

          const float prob = 1.0f / (1.0f + std::exp(-best_logit));
          float ltrb[4];
          for (int k = 0; k < 4; ++k) {
            const float* d = row + k * kRegMax;
            float m = d[0];
            for (int l = 1; l < kRegMax; ++l) {
              if (d[l] > m) m = d[l];
            }
            float sum = 0.0f;
            float acc = 0.0f;
            for (int l = 0; l < kRegMax; ++l) {
              const float e = std::exp(d[l] - m);
              sum += e;
              acc += static_cast<float>(l) * e;
            }
            ltrb[k] = (sum > 0.0f ? (acc / sum) : 0.0f) * static_cast<float>(stride);
          }

          const float cx = (static_cast<float>(gx) + 0.5f) * static_cast<float>(stride);
          Detection det;
          det.x0 = cx - ltrb[0];
          det.y0 = cy - ltrb[1];
          det.x1 = cx + ltrb[2];
          det.y1 = cy + ltrb[3];
          det.score = prob;
          det.class_id = best_cls;
          proposals_.push_back(det);
        }
      }
      row_offset += grid_w * grid_h;
    }

    std::sort(
        proposals_.begin(), proposals_.end(),
        [](const Detection& a, const Detection& b) { return a.score > b.score; });

    kept_.clear();
    for (const Detection& cand : proposals_) {
      bool suppressed = false;
      for (const Detection& prev : kept_) {
        if (prev.class_id == cand.class_id && ComputeIoU(cand, prev) > nms_thresh_) {
          suppressed = true;
          break;
        }
      }
      if (!suppressed) {
        kept_.push_back(cand);
        if (static_cast<int>(kept_.size()) >= max_detections_) break;
      }
    }

    const char* backend_cstr = nullptr;
    std::string backend = "cpu";
    if (raw_pkt.Metadata("ncnn.backend", &backend_cstr) && backend_cstr && *backend_cstr) {
      backend = backend_cstr;
    }
    double infer_ms = 0.0;
    raw_pkt.Metadata("ncnn.infer_ms", &infer_ms);
    int64_t model_loads = 1;
    raw_pkt.Metadata("ncnn.model_loads", &model_loads);

    const auto t1 = std::chrono::steady_clock::now();
    const int64_t post_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    const float inv_w = 1.0f / static_cast<float>(img_w);
    const float inv_h = 1.0f / static_cast<float>(img_h);

    std::string json;
    json.reserve(256 + kept_.size() * 96);
    char hdr[256];
    std::snprintf(
        hdr, sizeof(hdr),
        R"JSON({"backend":"%s","infer_ms":%.2f,"model_loads":%lld,"img_w":%d,"img_h":%d,"pad_w":%d,"pad_h":%d,"pre_us":%lld,"post_us":%lld,"detections":[)JSON",
        backend.c_str(), infer_ms, static_cast<long long>(model_loads),
        img_w, img_h, pad_w, pad_h, pre_us, static_cast<long long>(post_us));
    json.append(hdr);

    bool first = true;
    for (const Detection& d : kept_) {
      const float x0 = std::clamp((d.x0 - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(img_w)) * inv_w;
      const float y0 = std::clamp((d.y0 - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(img_h)) * inv_h;
      const float x1 = std::clamp((d.x1 - static_cast<float>(pad_x)) / scale, 0.0f, static_cast<float>(img_w)) * inv_w;
      const float y1 = std::clamp((d.y1 - static_cast<float>(pad_y)) / scale, 0.0f, static_cast<float>(img_h)) * inv_h;
      if (x1 <= x0 + 0.002f || y1 <= y0 + 0.002f) continue;

      if (!first) json.push_back(',');
      first = false;
      char item[160];
      std::snprintf(
          item, sizeof(item),
          R"JSON({"cls":%d,"label":"%s","score":%.3f,"x0":%.4f,"y0":%.4f,"x1":%.4f,"y1":%.4f})JSON",
          d.class_id, kCocoClasses[d.class_id], d.score, x0, y0, x1, y1);
      json.append(item);
    }
    json.append("]}");

    cc.Emit(0, lmflow::Packet::FromStr(json.c_str()).At(raw_pkt.Timestamp()));
    return lmflow::Status::Ok();
  }

 private:
  float score_thresh_ = 0.30f;
  float nms_thresh_ = 0.45f;
  float logit_thresh_ = -0.847298f;
  int max_detections_ = 25;
  std::vector<Detection> proposals_;
  std::vector<Detection> kept_;
};

}  // namespace

void RegisterYoloVisionKernels() {
  static std::once_flag once;
  std::call_once(once, []() {
    lmflow::RegisterKernel<YoloPreprocessKernel>("YoloPreprocessKernel");
    lmflow::RegisterKernel<lmflow_ncnn::NcnnInferKernel>("NcnnInfer");
    lmflow::RegisterKernel<YoloDecodeKernel>("YoloDecodeKernel");
  });
}

std::string GetVulkanDeviceSummary() {
#if NCNN_VULKAN
  const int idx = lmflow_ncnn::EnsureVulkanDevice(-1);
  if (idx >= 0) {
    const char* name = ncnn::get_gpu_info(idx).device_name();
    if (name && *name) return std::string(name);
  }
#endif
  return "unavailable";
}

}  // namespace lmflow_yolov8
