#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "mat.h"
#include "net.h"
#include "platform.h"
#if NCNN_VULKAN
#include "allocator.h"
#include "gpu.h"
#endif

#include <lmflow/flow.hpp>
#if defined(__has_include)
#if __has_include(<lmflow/gpu_buffer.hpp>)
#include <lmflow/gpu_buffer.hpp>
#define LMFLOW_NCNN_HAS_GPU_BUFFER 1
#endif
#endif
#ifndef LMFLOW_NCNN_HAS_GPU_BUFFER
#define LMFLOW_NCNN_HAS_GPU_BUFFER 0
#endif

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

#if !defined(__APPLE__)
inline uint64_t QueryExtHostPointerAlignment(const ncnn::VulkanDevice* vkdev) {
  if (!vkdev || !vkdev->info.support_VK_EXT_external_memory_host() ||
      !vkdev->vkGetMemoryHostPointerPropertiesEXT ||
      !ncnn::vkGetPhysicalDeviceProperties2KHR) {
    return 0;
  }
  VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
  host_props.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
  VkPhysicalDeviceProperties2KHR props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR;
  props2.pNext = &host_props;
  ncnn::vkGetPhysicalDeviceProperties2KHR(vkdev->info.physical_device(),
                                          &props2);
  return static_cast<uint64_t>(host_props.minImportedHostPointerAlignment);
}

// RAII wrapper importing a page-aligned host-mapped GPU allocation directly
// into NCNN's VkDevice via VK_EXT_external_memory_host (zero memcpy).
class ScopedVkExtHostBuffer {
 public:
  ScopedVkExtHostBuffer() = default;
  ~ScopedVkExtHostBuffer() { Reset(); }
  ScopedVkExtHostBuffer(const ScopedVkExtHostBuffer&) = delete;
  ScopedVkExtHostBuffer& operator=(const ScopedVkExtHostBuffer&) = delete;

  bool Import(const ncnn::VulkanDevice* vkdev, void* host_ptr,
              uint64_t mapped_capacity, uint64_t required_bytes,
              uint64_t min_align) {
    Reset();
    if (!vkdev || !host_ptr || min_align == 0 || required_bytes == 0 ||
        !vkdev->info.support_VK_EXT_external_memory_host() ||
        !vkdev->vkGetMemoryHostPointerPropertiesEXT ||
        !ncnn::vkCreateBuffer || !ncnn::vkGetBufferMemoryRequirements ||
        !ncnn::vkAllocateMemory || !ncnn::vkBindBufferMemory) {
      return false;
    }
    const auto addr = reinterpret_cast<uintptr_t>(host_ptr);
    if ((addr % static_cast<uintptr_t>(min_align)) != 0) {
      return false;
    }
    const uint64_t aligned_size =
        ((required_bytes + min_align - 1) / min_align) * min_align;
    if (aligned_size == 0 || aligned_size > mapped_capacity) {
      return false;
    }

    VkMemoryHostPointerPropertiesEXT hp{};
    hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (vkdev->vkGetMemoryHostPointerPropertiesEXT(
            vkdev->vkdevice(),
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr,
            &hp) != VK_SUCCESS ||
        hp.memoryTypeBits == 0) {
      return false;
    }

    VkExternalMemoryBufferCreateInfo ext_buf_ci{};
    ext_buf_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_buf_ci.handleTypes =
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo buf_ci{};
    buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_ci.pNext = &ext_buf_ci;
    buf_ci.size = static_cast<VkDeviceSize>(aligned_size);
    buf_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (ncnn::vkCreateBuffer(vkdev->vkdevice(), &buf_ci, nullptr, &buffer_) !=
        VK_SUCCESS) {
      buffer_ = VK_NULL_HANDLE;
      return false;
    }
    vkdev_ = vkdev;

    VkMemoryRequirements req{};
    ncnn::vkGetBufferMemoryRequirements(vkdev_->vkdevice(), buffer_, &req);
    const uint32_t valid_bits = req.memoryTypeBits & hp.memoryTypeBits;
    if (valid_bits == 0 || req.size > mapped_capacity) {
      Reset();
      return false;
    }
    const uint64_t alloc_size =
        ((static_cast<uint64_t>(req.size) + min_align - 1) / min_align) *
        min_align;
    if (alloc_size > mapped_capacity) {
      Reset();
      return false;
    }

    const uint32_t mem_idx = vkdev_->find_memory_index(
        valid_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0);
    if (mem_idx == static_cast<uint32_t>(-1)) {
      Reset();
      return false;
    }

    VkImportMemoryHostPointerInfoEXT import_info{};
    import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    import_info.handleType =
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import_info.pHostPointer = host_ptr;

    VkMemoryAllocateInfo alloc_ci{};
    alloc_ci.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_ci.pNext = &import_info;
    alloc_ci.allocationSize = static_cast<VkDeviceSize>(alloc_size);
    alloc_ci.memoryTypeIndex = mem_idx;

    if (ncnn::vkAllocateMemory(vkdev_->vkdevice(), &alloc_ci, nullptr,
                               &memory_) != VK_SUCCESS) {
      memory_ = VK_NULL_HANDLE;
      Reset();
      return false;
    }

    if (ncnn::vkBindBufferMemory(vkdev_->vkdevice(), buffer_, memory_, 0) !=
        VK_SUCCESS) {
      Reset();
      return false;
    }

    buf_mem_.buffer = buffer_;
    buf_mem_.offset = 0;
    buf_mem_.capacity = static_cast<size_t>(alloc_size);
    buf_mem_.memory = memory_;
    buf_mem_.mapped_ptr = nullptr;
    buf_mem_.memory_type_index = mem_idx;
    buf_mem_.access_flags = VK_ACCESS_HOST_WRITE_BIT |
                            VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_MEMORY_WRITE_BIT;
    buf_mem_.stage_flags = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    buf_mem_.refcount = 1;
    return true;
  }

  ncnn::VkBufferMemory* memory_view() { return &buf_mem_; }

  void Reset() {
    if (vkdev_) {
      if (buffer_ != VK_NULL_HANDLE && ncnn::vkDestroyBuffer) {
        ncnn::vkDestroyBuffer(vkdev_->vkdevice(), buffer_, nullptr);
      }
      if (memory_ != VK_NULL_HANDLE && ncnn::vkFreeMemory) {
        ncnn::vkFreeMemory(vkdev_->vkdevice(), memory_, nullptr);
      }
    }
    vkdev_ = nullptr;
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
  }

 private:
  const ncnn::VulkanDevice* vkdev_ = nullptr;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  ncnn::VkBufferMemory buf_mem_{};
};
#else
// Homebrew macOS builds libncnn.dylib with hidden visibility for internal
// ncnn::vk* symbols (and MoltenVK does not expose VK_EXT_external_memory_host).
// Apple Silicon unified memory still uses Path C (zero-copy HostMapGuard).
inline uint64_t QueryExtHostPointerAlignment(const ncnn::VulkanDevice*) {
  return 0;
}
#endif  // !defined(__APPLE__)
#endif  // NCNN_VULKAN

class NcnnInferKernel : public lmflow::Kernel {
 public:
  static void GetContract(lmflow::Contract& c) {
#if LMFLOW_NCNN_HAS_GPU_BUFFER
    // Accepts both built-in CPU Buffer and cross-plugin lmflow.gpu.Buffer.
    c.InputSetAny(0);
    lmflow::gpu::RegisterType();
#else
    c.InputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
#endif
    c.OutputSetBuiltin(0, LMFLOW_TYPE_BUFFER);
  }

  ~NcnnInferKernel() noexcept(false) override {
    net_.clear();
    loaded_ = false;
  }

  lmflow::Status Initialize(lmflow::Context& cc) override {
#if LMFLOW_NCNN_HAS_GPU_BUFFER
    lmflow::gpu::RegisterType();
#endif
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
    [[maybe_unused]] const int vulkan_device_index =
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
#if NCNN_VULKAN
    vkdev_ = nullptr;
    ext_host_align_ = 0;
#endif
    if (use_vulkan_requested_) {
#if NCNN_VULKAN
      const int gpu_idx = EnsureVulkanDevice(vulkan_device_index);
      if (gpu_idx >= 0) {
        net_.set_vulkan_device(gpu_idx);
        net_.opt.use_vulkan_compute = true;
        active_backend_ = "vulkan";
        vkdev_ = net_.vulkan_device();
        ext_host_align_ = QueryExtHostPointerAlignment(vkdev_);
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

    int w = 0;
    int h = 1;
    int c = 1;
    int mat_dims = 0;
    bool input_had_batch = false;
    const char* input_source = "cpu_buffer";
    ncnn::Mat out;
    double infer_ms = 0.0;

    auto parse_shape = [&](int ndim, const int64_t* shape) -> const char* {
      if (ndim == 1) {
        w = static_cast<int>(shape[0]);
        mat_dims = 1;
      } else if (ndim == 2) {
        h = static_cast<int>(shape[0]);
        w = static_cast<int>(shape[1]);
        mat_dims = 2;
      } else if (ndim == 3) {
        c = static_cast<int>(shape[0]);
        h = static_cast<int>(shape[1]);
        w = static_cast<int>(shape[2]);
        mat_dims = 3;
      } else if (ndim == 4) {
        if (shape[0] != 1) {
          return "NcnnInfer: 4D input tensor must have batch size 1";
        }
        input_had_batch = true;
        c = static_cast<int>(shape[1]);
        h = static_cast<int>(shape[2]);
        w = static_cast<int>(shape[3]);
        mat_dims = 3;
      } else {
        return "NcnnInfer: input tensor rank must be 1, 2, 3, or 4";
      }
      if (w <= 0 || h <= 0 || c <= 0) {
        return "NcnnInfer: all tensor dimensions must be positive";
      }
      return nullptr;
    };

    auto make_cpu_mat = [&](void* raw_ptr, ncnn::Mat* owned_fallback) -> ncnn::Mat {
      if (mat_dims == 1) {
        return ncnn::Mat(w, raw_ptr, sizeof(float));
      }
      if (mat_dims == 2) {
        return ncnn::Mat(w, h, raw_ptr, sizeof(float));
      }
      const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
      if (c == 1 || (plane % 4) == 0) {
        // Exact 16-byte cstep match: zero-copy external memory view.
        return ncnn::Mat(w, h, c, raw_ptr, sizeof(float));
      }
      // Odd plane size where ncnn::Mat pads each channel to 16-byte cstep.
      owned_fallback->create(w, h, c, sizeof(float));
      const auto* src_f = static_cast<const float*>(raw_ptr);
      for (int ch = 0; ch < c; ++ch) {
        std::memcpy(owned_fallback->channel(ch),
                    src_f + static_cast<size_t>(ch) * plane,
                    plane * sizeof(float));
      }
      return *owned_fallback;
    };

#if LMFLOW_NCNN_HAS_GPU_BUFFER
    if (const LMFlowGpuBuffer* gpu = lmflow::gpu::TryGet(pkt)) {
      if (gpu->dtype != LMFLOW_DTYPE_F32) {
        return cc.Fail("NcnnInfer: LMFlowGpuBuffer input must have dtype F32");
      }
      if (gpu->ndim > 0) {
        if (const char* err =
                parse_shape(static_cast<int>(gpu->ndim), gpu->tensor_shape)) {
          return cc.Fail(err);
        }
      } else if (gpu->width > 0 && gpu->height > 0 && gpu->channels > 0) {
        c = static_cast<int>(gpu->channels);
        h = static_cast<int>(gpu->height);
        w = static_cast<int>(gpu->width);
        mat_dims = 3;
      } else {
        return cc.Fail("NcnnInfer: LMFlowGpuBuffer missing valid tensor shape");
      }

      const uint64_t plane_elems =
          static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
      const uint64_t required_bytes =
          plane_elems * static_cast<uint64_t>(c) * sizeof(float);
      [[maybe_unused]] const bool vkmat_contiguous =
          (mat_dims < 3) || (c == 1) || ((plane_elems % 4) == 0);
      bool ran_vkmat = false;

#if NCNN_VULKAN
      // Path A: Same-VkDevice direct VkBuffer -> ncnn::VkMat (zero CPU touch).
      if (active_backend_ == "vulkan" && vkdev_ != nullptr &&
          vkmat_contiguous && gpu->handle_kind == LMFLOW_GPU_HANDLE_VK_BUFFER &&
          gpu->handle.vk_buffer.device == vkdev_->vkdevice() &&
          gpu->handle.vk_buffer.buffer != 0) {
        const int wst = lmflow::gpu::WaitReady(*gpu);
        if (wst != LMFLOW_OK) {
          return cc.Fail(
              ("NcnnInfer: GpuBuffer sync wait failed (status=" +
               std::to_string(wst) + ")")
                  .c_str());
        }
        ncnn::VkBufferMemory mem{};
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || defined(__aarch64__)
        mem.buffer = reinterpret_cast<VkBuffer>(
            static_cast<uintptr_t>(gpu->handle.vk_buffer.buffer));
        mem.memory = reinterpret_cast<VkDeviceMemory>(
            static_cast<uintptr_t>(gpu->handle.vk_buffer.memory));
#else
        mem.buffer = static_cast<VkBuffer>(gpu->handle.vk_buffer.buffer);
        mem.memory = static_cast<VkDeviceMemory>(gpu->handle.vk_buffer.memory);
#endif
        mem.offset = static_cast<size_t>(gpu->handle.vk_buffer.offset);
        const uint64_t vk_cap = gpu->handle.vk_buffer.allocation_size > 0
                                    ? gpu->handle.vk_buffer.allocation_size
                                    : required_bytes;
        mem.capacity = static_cast<size_t>(vk_cap);
        mem.mapped_ptr = nullptr;
        mem.memory_type_index = gpu->handle.vk_buffer.memory_type_index;
        mem.access_flags =
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        mem.stage_flags = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        mem.refcount = 1;

        ncnn::VkMat vk_in;
        if (mat_dims == 1) {
          vk_in = ncnn::VkMat(w, &mem, sizeof(float), nullptr);
        } else if (mat_dims == 2) {
          vk_in = ncnn::VkMat(w, h, &mem, sizeof(float), nullptr);
        } else {
          vk_in = ncnn::VkMat(w, h, c, &mem, sizeof(float), nullptr);
        }

        const auto t0 = std::chrono::steady_clock::now();
        {
          ncnn::Extractor ex = net_.create_extractor();
          ex.set_light_mode(light_mode_);
          if (ex.input(input_name_.c_str(), vk_in) != 0) {
            return cc.Fail(
                ("NcnnInfer: Extractor::input(VkMat) failed for blob '" +
                 input_name_ + "'")
                    .c_str());
          }
          if (ex.extract(output_name_.c_str(), out) != 0) {
            return cc.Fail(
                ("NcnnInfer: Extractor::extract failed for blob '" +
                 output_name_ + "'")
                    .c_str());
          }
        }
        const auto t1 = std::chrono::steady_clock::now();
        infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        input_source = "gpu_vk_direct";
        cc.CounterAdd("ncnn.gpu_zero_copy_vk_direct", 1);
        ran_vkmat = true;
      }
#endif  // NCNN_VULKAN

      if (!ran_vkmat) {
        std::unique_ptr<lmflow::gpu::HostMapGuard> map;
        try {
          map = std::make_unique<lmflow::gpu::HostMapGuard>(*gpu);
        } catch (const std::exception& e) {
          return cc.Fail(
              (std::string("NcnnInfer: GpuBuffer host_map failed: ") + e.what())
                  .c_str());
        }
        if (!map->data() || map->byte_size() < required_bytes) {
          return cc.Fail(
              "NcnnInfer: mapped GpuBuffer smaller than tensor shape");
        }

#if NCNN_VULKAN && !defined(__APPLE__)
        // Path B: Cross-device zero-copy VK_EXT_external_memory_host -> VkMat.
        if (active_backend_ == "vulkan" && vkdev_ != nullptr &&
            vkmat_contiguous && ext_host_align_ > 0) {
          uint64_t mapped_cap = static_cast<uint64_t>(map->byte_size());
          if (gpu->handle_kind == LMFLOW_GPU_HANDLE_VK_BUFFER &&
              gpu->handle.vk_buffer.offset == 0 &&
              gpu->handle.vk_buffer.allocation_size >= mapped_cap &&
              (gpu->handle.vk_buffer.allocation_size % ext_host_align_) == 0) {
            mapped_cap = gpu->handle.vk_buffer.allocation_size;
          }
          ScopedVkExtHostBuffer imported;
          if (imported.Import(vkdev_, const_cast<void*>(map->data()),
                              mapped_cap, required_bytes, ext_host_align_)) {
            ncnn::VkMat vk_in;
            if (mat_dims == 1) {
              vk_in =
                  ncnn::VkMat(w, imported.memory_view(), sizeof(float), nullptr);
            } else if (mat_dims == 2) {
              vk_in = ncnn::VkMat(w, h, imported.memory_view(), sizeof(float),
                                  nullptr);
            } else {
              vk_in = ncnn::VkMat(w, h, c, imported.memory_view(),
                                  sizeof(float), nullptr);
            }
            const auto t0 = std::chrono::steady_clock::now();
            bool ok = false;
            {
              ncnn::Extractor ex = net_.create_extractor();
              ex.set_light_mode(light_mode_);
              if (ex.input(input_name_.c_str(), vk_in) == 0 &&
                  ex.extract(output_name_.c_str(), out) == 0) {
                ok = true;
              }
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (ok) {
              infer_ms =
                  std::chrono::duration<double, std::milli>(t1 - t0).count();
              input_source = "gpu_vk_ext_host";
              cc.CounterAdd("ncnn.gpu_zero_copy_ext_host", 1);
              ran_vkmat = true;
            }
          }
        }
#endif  // NCNN_VULKAN && !defined(__APPLE__)

        // Path C: Zero-copy mapped ncnn::Mat view over unified/mapped memory.
        if (!ran_vkmat) {
          ncnn::Mat owned_fallback;
          ncnn::Mat in =
              make_cpu_mat(const_cast<void*>(map->data()), &owned_fallback);
          const auto t0 = std::chrono::steady_clock::now();
          ncnn::Extractor ex = net_.create_extractor();
          ex.set_light_mode(light_mode_);
          if (ex.input(input_name_.c_str(), in) != 0) {
            return cc.Fail(
                ("NcnnInfer: Extractor::input failed for blob '" + input_name_ +
                 "'")
                    .c_str());
          }
          if (ex.extract(output_name_.c_str(), out) != 0) {
            return cc.Fail(
                ("NcnnInfer: Extractor::extract failed for blob '" +
                 output_name_ + "'")
                    .c_str());
          }
          const auto t1 = std::chrono::steady_clock::now();
          infer_ms =
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          input_source = "gpu_host_map";
          cc.CounterAdd("ncnn.gpu_host_map_view", 1);
        }
      }
    } else
#endif  // LMFLOW_NCNN_HAS_GPU_BUFFER
    {
      LMFlowBuffer buf{};
      if (!pkt.AsBuffer(&buf)) {
        return cc.Fail("NcnnInfer: input 0 must be a Buffer or GpuBuffer");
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
      if (const char* err =
              parse_shape(static_cast<int>(buf.ndim), buf.shape)) {
        return cc.Fail(err);
      }

      ncnn::Mat owned_fallback;
      ncnn::Mat in = make_cpu_mat(buf.data, &owned_fallback);
      const auto t0 = std::chrono::steady_clock::now();
      ncnn::Extractor ex = net_.create_extractor();
      ex.set_light_mode(light_mode_);
      if (ex.input(input_name_.c_str(), in) != 0) {
        return cc.Fail(
            ("NcnnInfer: Extractor::input failed for blob '" + input_name_ +
             "'")
                .c_str());
      }
      if (ex.extract(output_name_.c_str(), out) != 0) {
        return cc.Fail(
            ("NcnnInfer: Extractor::extract failed for blob '" + output_name_ +
             "'")
                .c_str());
      }
      const auto t1 = std::chrono::steady_clock::now();
      infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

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
    out_pkt.SetMetadata("ncnn.input_source", input_source);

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
#if NCNN_VULKAN
    vkdev_ = nullptr;
    ext_host_align_ = 0;
#endif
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
#if NCNN_VULKAN
  const ncnn::VulkanDevice* vkdev_ = nullptr;
  uint64_t ext_host_align_ = 0;
#endif
  int64_t model_loads_ = 0;
  std::atomic<int64_t> inferences_{0};
};

}  // namespace lmflow_ncnn
