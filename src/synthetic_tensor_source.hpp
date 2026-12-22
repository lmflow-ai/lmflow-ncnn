#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <lmflow/flow.hpp>

namespace lmflow_ncnn {

// Deterministic float32 CHW tensor generator matching python/run_prototype.py
// bit-for-bit so the exact same YAML pipeline can be verified across Python and CLI.
class SyntheticTensorSourceKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    num_frames_ = cc.OptionI64("num_frames", 8);
    channels_ = cc.OptionI64("channels", 3);
    height_ = cc.OptionI64("height", 16);
    width_ = cc.OptionI64("width", 16);
    interval_us_ = cc.OptionI64("interval_us", 33333);
    include_batch_dim_ = cc.OptionBool("include_batch_dim", false);

    if (num_frames_ < 0 || channels_ <= 0 || height_ <= 0 || width_ <= 0 ||
        interval_us_ <= 0) {
      return cc.Fail(
          "SyntheticTensorSource: dimensions, num_frames, and interval_us must "
          "be valid");
    }
    emitted_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    emitted_ = 0;
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (emitted_ >= num_frames_) {
      cc.SourceDone();
      return lmflow::Status::Ok();
    }

    const int64_t f = emitted_;
    std::vector<int64_t> shape;
    if (include_batch_dim_) {
      shape = {1, channels_, height_, width_};
    } else {
      shape = {channels_, height_, width_};
    }

    LMFlowBuffer buf{};
    lmflow::Packet pkt = lmflow::Packet::NewBuffer(
        static_cast<uint32_t>(shape.size()), shape.data(), LMFLOW_DTYPE_F32,
        &buf);
    if (pkt.IsEmpty() || !buf.data) {
      return cc.Fail("SyntheticTensorSource: failed to allocate output Buffer");
    }

    auto* ptr = static_cast<float*>(buf.data);
    const float inv_h = 1.0f / static_cast<float>(height_);
    const float inv_w = 1.0f / static_cast<float>(width_);
    const float phase = static_cast<float>(f % 4);
    for (int64_t c = 0; c < channels_; ++c) {
      const float c_bias = (c == (f % channels_)) ? 1.0f : 0.15f;
      for (int64_t y = 0; y < height_; ++y) {
        for (int64_t x = 0; x < width_; ++x) {
          const size_t idx =
              (static_cast<size_t>(c) * static_cast<size_t>(height_) +
               static_cast<size_t>(y)) *
                  static_cast<size_t>(width_) +
              static_cast<size_t>(x);
          const float gx = static_cast<float>(x) * inv_w;
          const float gy = static_cast<float>(y) * inv_h;
          ptr[idx] = c_bias * (0.25f + 0.5f * gx + 0.25f * gy) + 0.05f * phase;
        }
      }
    }

    pkt.At(f * interval_us_);
    pkt.SetMetadata("frame_index", f);

    emitted_ += 1;
    cc.CounterAdd("ncnn.source_frames", 1);
    cc.Emit(0, std::move(pkt));
    return lmflow::Status::Ok();
  }

 private:
  int64_t num_frames_ = 8;
  int64_t channels_ = 3;
  int64_t height_ = 16;
  int64_t width_ = 16;
  int64_t interval_us_ = 33333;
  bool include_batch_dim_ = false;
  int64_t emitted_ = 0;
};

}  // namespace lmflow_ncnn
