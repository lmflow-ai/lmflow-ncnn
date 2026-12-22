#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>

#include <lmflow/flow.hpp>

namespace lmflow_ncnn {

class TopKClassifyKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_STR);
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    output_path_ = cc.OptionStr("output_path", "");
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& cc) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (file_.is_open()) file_.close();
    if (!output_path_.empty()) {
      file_.open(output_path_, std::ios::out | std::ios::trunc);
      if (!file_.good()) {
        return cc.Fail(
            ("TopKClassify: cannot open output_path: " + output_path_).c_str());
      }
    }
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    lmflow::Packet pkt = cc.Input(0);
    if (pkt.IsEmpty()) {
      return cc.Fail("TopKClassify: input 0 is empty");
    }

    LMFlowBuffer buf{};
    if (!pkt.AsBuffer(&buf)) {
      return cc.Fail("TopKClassify: input 0 must be a Buffer");
    }
    if (buf.device != LMFLOW_DEVICE_CPU || buf.dtype != LMFLOW_DTYPE_F32 ||
        !buf.data || buf.ndim == 0) {
      return cc.Fail(
          "TopKClassify: input 0 must be a non-empty CPU F32 buffer");
    }

    size_t n = 1;
    for (int32_t d = 0; d < buf.ndim; ++d) {
      if (buf.shape[d] <= 0) {
        return cc.Fail("TopKClassify: invalid buffer shape");
      }
      n *= static_cast<size_t>(buf.shape[d]);
    }

    const auto* vals = static_cast<const float*>(buf.data);
    int64_t best_idx = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    double sq_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const float v = vals[i];
      if (!std::isfinite(v)) {
        return cc.Fail("TopKClassify: non-finite logit encountered");
      }
      if (v > best_val) {
        best_val = v;
        best_idx = static_cast<int64_t>(i);
      }
      sum += static_cast<double>(v);
      sq_sum += static_cast<double>(v) * static_cast<double>(v);
    }
    const double l2 = std::sqrt(sq_sum);

    int64_t frame_index = -1;
    int64_t model_loads = 0;
    double infer_ms = 0.0;
    const char* backend_cstr = nullptr;
    pkt.Metadata("frame_index", &frame_index);
    pkt.Metadata("ncnn.model_loads", &model_loads);
    pkt.Metadata("ncnn.infer_ms", &infer_ms);
    pkt.Metadata("ncnn.backend", &backend_cstr);
    const char* backend = backend_cstr ? backend_cstr : "unknown";

    char buf_str[512];
    std::snprintf(
        buf_str, sizeof(buf_str),
        "{\"frame_index\":%lld,\"timestamp_us\":%lld,\"num_classes\":%zu,"
        "\"top_class\":%lld,\"top_score\":%.6f,\"sum\":%.6f,\"l2_norm\":%.6f,"
        "\"backend\":\"%s\",\"model_loads\":%lld,\"infer_ms\":%.4f}",
        static_cast<long long>(frame_index),
        static_cast<long long>(pkt.Timestamp()), n,
        static_cast<long long>(best_idx), static_cast<double>(best_val), sum,
        l2, backend, static_cast<long long>(model_loads), infer_ms);

    const std::string line(buf_str);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (file_.is_open()) {
        file_ << line << '\n';
      }
    }

    lmflow::Packet out = lmflow::Packet::FromStr(line.c_str());
    out.At(pkt.Timestamp());
    out.SetMetadata("top_class", best_idx);
    out.SetMetadata("top_score", static_cast<double>(best_val));
    out.SetMetadata("frame_index", frame_index);
    cc.CounterAdd("ncnn.classified", 1);
    cc.Emit(0, std::move(out));
    return lmflow::Status::Ok();
  }

  lmflow::Status EndRun(lmflow::Context& /*cc*/) override {
    std::lock_guard<std::mutex> lk(mu_);
    if (file_.is_open()) {
      file_.flush();
      file_.close();
    }
    return lmflow::Status::Ok();
  }

 private:
  std::string output_path_;
  std::mutex mu_;
  std::ofstream file_;
};

}  // namespace lmflow_ncnn
