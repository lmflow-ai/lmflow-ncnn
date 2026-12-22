#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "mat.h"
#include "net.h"
#include "platform.h"
#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <lmflow/flow.hpp>

namespace lmflow_ncnn {

#if NCNN_VULKAN
inline bool IsVirtualOrSoftwareGpu(const ncnn::GpuInfo& info) {
  // NCNN GpuInfo::type(): 0=discrete, 1=integrated, 2=virtual, 3=cpu.
  if (info.type() != 0 && info.type() != 1) {
    return true;
  }
  const char* raw_name = info.device_name();
  if (!raw_name) return true;
  std::string lower(raw_name);
  for (char& ch : lower) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  // MoltenVK on macOS VMs reports "Apple Paravirtual device" as integrated
  // (type=1) due to unified memory even though VM paravirtual Metal compute
  // is unsupported; exclude paravirtual/software renderers from auto-select.
  return lower.find("paravirtual") != std::string::npos ||
         lower.find("llvmpipe") != std::string::npos ||
         lower.find("lavapipe") != std::string::npos ||
         lower.find("swiftshader") != std::string::npos ||
         lower.find("software") != std::string::npos ||
         lower.find("basic render") != std::string::npos;
}

inline int EnsureVulkanDevice(int requested_index) {
  static std::once_flag once;
  static int gpu_count = 0;
  static int best_hardware_gpu = -1;
  std::call_once(once, []() {
    if (ncnn::create_gpu_instance() != 0) {
      gpu_count = 0;
      best_hardware_gpu = -1;
      return;
    }
    gpu_count = ncnn::get_gpu_count();
    uint32_t best_score = 0;
    for (int i = 0; i < gpu_count; ++i) {
      const ncnn::GpuInfo& info = ncnn::get_gpu_info(i);
      if (!IsVirtualOrSoftwareGpu(info)) {
        const uint32_t score = info.rough_score();
        if (best_hardware_gpu < 0 || score > best_score) {
          best_hardware_gpu = i;
          best_score = score;
        }
      }
    }
  });
  if (requested_index >= 0) {
    return requested_index < gpu_count ? requested_index : -1;
  }
  return best_hardware_gpu;
}
#endif

class NcnnInferKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  ~NcnnInferKernel() noexcept(false) override {
    net_.clear();
    loaded_ = false;
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
    const char* param_cstr = nullptr;
    if (cc.RequireOption("param_path", &param_cstr) != LMFLOW_OK ||
        !param_cstr || !*param_cstr) {
      return cc.Fail("NcnnInfer: option 'param_path' is required");
    }
    const char* bin_cstr = nullptr;
    if (cc.RequireOption("bin_path", &bin_cstr) != LMFLOW_OK || !bin_cstr ||
        !*bin_cstr) {
      return cc.Fail("NcnnInfer: option 'bin_path' is required");
    }
    param_path_ = param_cstr;
    bin_path_ = bin_cstr;

    {
      std::ifstream pf(param_path_);
      if (!pf.good()) {
        return cc.Fail(
            ("NcnnInfer: cannot open param_path: " + param_path_).c_str());
      }
      std::ifstream bf(bin_path_, std::ios::binary);
      if (!bf.good()) {
        return cc.Fail(
            ("NcnnInfer: cannot open bin_path: " + bin_path_).c_str());
      }
    }

    input_name_ = cc.OptionStr("input_name", "in0");
    output_name_ = cc.OptionStr("output_name", "out0");
    if (input_name_.empty() || output_name_.empty()) {
      return cc.Fail(
          "NcnnInfer: 'input_name' and 'output_name' must be non-empty");
    }

    const int64_t threads = cc.OptionI64("num_threads", 2);
    if (threads < 1 || threads > 256) {
      return cc.Fail("NcnnInfer: 'num_threads' must be in [1, 256]");
    }
    num_threads_ = static_cast<int>(threads);
    use_vulkan_requested_ = cc.OptionBool("use_vulkan", false);
    vulkan_fallback_cpu_ = cc.OptionBool("vulkan_fallback_cpu", false);
    const int vulkan_device_index =
        static_cast<int>(cc.OptionI64("vulkan_device_index", -1));
    use_fp16_ = cc.OptionBool("use_fp16_storage", false);
    const bool use_coop_matrix = cc.OptionBool("use_cooperative_matrix", false);
    const bool use_subgroup_ops = cc.OptionBool("use_subgroup_ops", true);
    light_mode_ = cc.OptionBool("light_mode", true);
    keep_batch_dim_ = cc.OptionBool("keep_batch_dim", false);

    net_.clear();
    net_.opt = ncnn::Option();
    net_.opt.num_threads = num_threads_;
    net_.opt.lightmode = light_mode_;
    net_.opt.use_fp16_packed = use_fp16_;
    net_.opt.use_fp16_storage = use_fp16_;
    net_.opt.use_fp16_arithmetic = use_fp16_;
    net_.opt.use_cooperative_matrix = use_coop_matrix;
    net_.opt.use_subgroup_ops = use_subgroup_ops;

    active_backend_ = "cpu";
    if (use_vulkan_requested_) {
#if NCNN_VULKAN
      const int gpu_idx = EnsureVulkanDevice(vulkan_device_index);
      if (gpu_idx >= 0) {
        net_.set_vulkan_device(gpu_idx);
        net_.opt.use_vulkan_compute = true;
        active_backend_ = "vulkan";
      } else if (!vulkan_fallback_cpu_) {
        return cc.Fail(
            "NcnnInfer: use_vulkan=true requested but no physical Vulkan GPU "
            "device was found (set vulkan_fallback_cpu=true to fall back to CPU)");
      }
#else
      if (!vulkan_fallback_cpu_) {
        return cc.Fail(
            "NcnnInfer: use_vulkan=true requested but NCNN was built without "
            "NCNN_VULKAN (set vulkan_fallback_cpu=true to fall back to CPU)");
      }
#endif
    }

    if (net_.load_param(param_path_.c_str()) != 0) {
      return cc.Fail(
          ("NcnnInfer: ncnn::Net::load_param failed for " + param_path_)
              .c_str());
    }
    if (net_.load_model(bin_path_.c_str()) != 0) {
      net_.clear();
      return cc.Fail(
          ("NcnnInfer: ncnn::Net::load_model failed for " + bin_path_).c_str());
    }

    loaded_ = true;
    model_loads_ += 1;
    inferences_.store(0, std::memory_order_relaxed);
    cc.CounterAdd("ncnn.model_loads", 1);
    return lmflow::Status::Ok();
  }

  lmflow::Status BeginRun(lmflow::Context& /*cc*/) override {
    inferences_.store(0, std::memory_order_relaxed);
    return lmflow::Status::Ok();
  }

  lmflow::Status Process(lmflow::Context& cc) override {
    if (!loaded_) {
      return cc.Fail("NcnnInfer: model not initialized");
    }
    lmflow::Packet pkt = cc.Input(0);
    if (pkt.IsEmpty()) {
      return cc.Fail("NcnnInfer: input 0 is empty");
    }

    LMFlowBuffer buf{};
    if (!pkt.AsBuffer(&buf)) {
      return cc.Fail("NcnnInfer: input 0 must be a Buffer");
    }
    if (buf.device != LMFLOW_DEVICE_CPU) {
      return cc.Fail("NcnnInfer: only CPU buffers are supported on input 0");
    }
    if (buf.dtype != LMFLOW_DTYPE_F32) {
      return cc.Fail("NcnnInfer: input buffer must have dtype F32");
    }
    if (!buf.data) {
      return cc.Fail("NcnnInfer: input buffer data pointer is null");
    }

    // Parse shape: [W], [H, W], [C, H, W], or [1, C, H, W].
    const int ndim = static_cast<int>(buf.ndim);
    int w = 0;
    int h = 1;
    int c = 1;
    int mat_dims = 0;
    bool input_had_batch = false;

    if (ndim == 1) {
      w = static_cast<int>(buf.shape[0]);
      mat_dims = 1;
    } else if (ndim == 2) {
      h = static_cast<int>(buf.shape[0]);
      w = static_cast<int>(buf.shape[1]);
      mat_dims = 2;
    } else if (ndim == 3) {
      c = static_cast<int>(buf.shape[0]);
      h = static_cast<int>(buf.shape[1]);
      w = static_cast<int>(buf.shape[2]);
      mat_dims = 3;
    } else if (ndim == 4) {
      if (buf.shape[0] != 1) {
        return cc.Fail("NcnnInfer: 4D input tensor must have batch size 1");
      }
      input_had_batch = true;
      c = static_cast<int>(buf.shape[1]);
      h = static_cast<int>(buf.shape[2]);
      w = static_cast<int>(buf.shape[3]);
      mat_dims = 3;
    } else {
      return cc.Fail("NcnnInfer: input buffer rank must be 1, 2, 3, or 4");
    }

    if (w <= 0 || h <= 0 || c <= 0) {
      return cc.Fail("NcnnInfer: all tensor dimensions must be positive");
    }

    // Zero-copy external-memory ncnn::Mat view over contiguous float32 data.
    void* raw_ptr = buf.data;
    ncnn::Mat in;
    if (mat_dims == 1) {
      in = ncnn::Mat(w, raw_ptr, sizeof(float));
    } else if (mat_dims == 2) {
      in = ncnn::Mat(w, h, raw_ptr, sizeof(float));
    } else {
      in = ncnn::Mat(w, h, c, raw_ptr, sizeof(float));
    }

    const auto t0 = std::chrono::steady_clock::now();
    ncnn::Extractor ex = net_.create_extractor();
    ex.set_light_mode(light_mode_);

    if (ex.input(input_name_.c_str(), in) != 0) {
      return cc.Fail(
          ("NcnnInfer: Extractor::input failed for blob '" + input_name_ + "'")
              .c_str());
    }

    ncnn::Mat out;
    if (ex.extract(output_name_.c_str(), out) != 0) {
      return cc.Fail(
          ("NcnnInfer: Extractor::extract failed for blob '" + output_name_ +
           "'")
              .c_str());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double infer_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (out.empty() || out.dims < 1 || out.dims > 4) {
      return cc.Fail(
          "NcnnInfer: extracted output Mat is empty or has unsupported dims");
    }

    std::vector<int64_t> out_shape;
    if (keep_batch_dim_ && input_had_batch) {
      out_shape.push_back(1);
    }
    if (out.dims == 1) {
      out_shape.push_back(out.w);
    } else if (out.dims == 2) {
      out_shape.push_back(out.h);
      out_shape.push_back(out.w);
    } else if (out.dims == 3) {
      out_shape.push_back(out.c);
      out_shape.push_back(out.h);
      out_shape.push_back(out.w);
    } else {
      out_shape.push_back(out.c);
      out_shape.push_back(out.d);
      out_shape.push_back(out.h);
      out_shape.push_back(out.w);
    }

    LMFlowBuffer out_buf{};
    lmflow::Packet out_pkt = lmflow::Packet::NewBuffer(
        static_cast<uint32_t>(out_shape.size()), out_shape.data(),
        LMFLOW_DTYPE_F32, &out_buf);
    if (out_pkt.IsEmpty() || !out_buf.data) {
      return cc.Fail("NcnnInfer: failed to allocate output Buffer packet");
    }

    // Copy contiguous float32 output while respecting ncnn::Mat::cstep padding.
    auto* dst = static_cast<float*>(out_buf.data);
    if (out.dims == 1) {
      std::memcpy(dst, static_cast<const float*>(out),
                  static_cast<size_t>(out.w) * sizeof(float));
    } else if (out.dims == 2) {
      for (int y = 0; y < out.h; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(out.w),
                    out.row(y), static_cast<size_t>(out.w) * sizeof(float));
      }
    } else if (out.dims == 3) {
      const size_t plane =
          static_cast<size_t>(out.h) * static_cast<size_t>(out.w);
      for (int q = 0; q < out.c; ++q) {
        const ncnn::Mat ch = out.channel(q);
        std::memcpy(dst + static_cast<size_t>(q) * plane,
                    static_cast<const float*>(ch), plane * sizeof(float));
      }
    } else {
      const size_t vol = static_cast<size_t>(out.d) *
                         static_cast<size_t>(out.h) *
                         static_cast<size_t>(out.w);
      for (int q = 0; q < out.c; ++q) {
        const ncnn::Mat ch = out.channel(q);
        std::memcpy(dst + static_cast<size_t>(q) * vol,
                    static_cast<const float*>(ch), vol * sizeof(float));
      }
    }

    out_pkt.At(pkt.Timestamp());
    out_pkt.SetMetadata("ncnn.backend", active_backend_.c_str());
    out_pkt.SetMetadata("ncnn.infer_ms", infer_ms);
    out_pkt.SetMetadata("ncnn.model_loads", model_loads_);
    out_pkt.SetMetadata("ncnn.input_blob", input_name_.c_str());
    out_pkt.SetMetadata("ncnn.output_blob", output_name_.c_str());

    int64_t frame_idx = 0;
    if (pkt.Metadata("frame_index", &frame_idx)) {
      out_pkt.SetMetadata("frame_index", frame_idx);
    }

    inferences_.fetch_add(1, std::memory_order_relaxed);
    cc.CounterAdd("ncnn.inferences", 1);
    cc.Emit(0, std::move(out_pkt));
    return lmflow::Status::Ok();
  }

  lmflow::Status Shutdown(lmflow::Context& /*cc*/) override {
    net_.clear();
    loaded_ = false;
    return lmflow::Status::Ok();
  }

 private:
  ncnn::Net net_;
  bool loaded_ = false;
  std::string param_path_;
  std::string bin_path_;
  std::string input_name_ = "in0";
  std::string output_name_ = "out0";
  int num_threads_ = 2;
  bool use_vulkan_requested_ = false;
  bool vulkan_fallback_cpu_ = false;
  bool use_fp16_ = false;
  bool light_mode_ = true;
  bool keep_batch_dim_ = false;
  std::string active_backend_ = "cpu";
  int64_t model_loads_ = 0;
  std::atomic<int64_t> inferences_{0};
};

}  // namespace lmflow_ncnn
