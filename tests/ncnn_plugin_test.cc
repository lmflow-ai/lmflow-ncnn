#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <lmflow/flow.hpp>

#include "ncnn_infer.hpp"
#include "synthetic_tensor_source.hpp"
#include "topk_classify.hpp"

namespace lmflow_ncnn {
LMFLOW_REGISTER_KERNEL_AS(NcnnInferKernel, "NcnnInfer");
LMFLOW_REGISTER_KERNEL_AS(SyntheticTensorSourceKernel, "SyntheticTensorSource");
LMFLOW_REGISTER_KERNEL_AS(TopKClassifyKernel, "TopKClassify");
}  // namespace lmflow_ncnn

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond    \
                << std::endl;                                                \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

std::vector<float> MakeSyntheticFrame(int frame_idx, int c, int h, int w) {
  std::vector<float> out(static_cast<size_t>(c * h * w));
  const float inv_h = 1.0f / static_cast<float>(h);
  const float inv_w = 1.0f / static_cast<float>(w);
  const float phase = static_cast<float>(frame_idx % 4);
  for (int ch = 0; ch < c; ++ch) {
    const float c_bias = (ch == (frame_idx % c)) ? 1.0f : 0.15f;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const size_t idx = static_cast<size_t>((ch * h + y) * w + x);
        const float gx = static_cast<float>(x) * inv_w;
        const float gy = static_cast<float>(y) * inv_h;
        out[idx] = c_bias * (0.25f + 0.5f * gx + 0.25f * gy) + 0.05f * phase;
      }
    }
  }
  return out;
}

std::vector<float> TinyReferenceForward(const std::vector<float>& input, int h,
                                        int w) {
  std::vector<float> conv_w(108, 0.0f);
  for (int oc = 0; oc < 4; ++oc) {
    for (int ic = 0; ic < 3; ++ic) {
      for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
          float val = 0.0f;
          if (ic == (oc % 3)) {
            val = (ky == 1 && kx == 1)
                      ? 0.5f
                      : ((ky == 1 || kx == 1) ? 0.125f : 0.0f);
          } else if (oc == 3) {
            val = (ky == 1 && kx == 1) ? 0.25f : 0.0f;
          } else {
            val = (ky == 1 && kx == 1) ? -0.0625f : 0.0f;
          }
          conv_w[static_cast<size_t>(((oc * 3 + ic) * 3 + ky) * 3 + kx)] = val;
        }
      }
    }
  }
  const float conv_b[4] = {0.05f, 0.02f, -0.01f, 0.03f};
  const float fc_w[16] = {
      1.5f,  -0.4f, -0.3f, 0.2f,
      -0.3f, 1.6f,  -0.4f, 0.1f,
      -0.4f, -0.2f, 1.7f,  0.15f,
      -0.2f, -0.2f, -0.2f, 1.2f,
  };
  const float fc_b[4] = {0.1f, -0.05f, 0.02f, 0.0f};

  float pooled[4] = {0, 0, 0, 0};
  const float hw = static_cast<float>(h * w);
  for (int oc = 0; oc < 4; ++oc) {
    double acc = 0.0;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        double s = conv_b[oc];
        for (int ic = 0; ic < 3; ++ic) {
          const size_t w_base = static_cast<size_t>((oc * 3 + ic) * 9);
          for (int ky = 0; ky < 3; ++ky) {
            const int iy = y + ky - 1;
            if (iy < 0 || iy >= h) continue;
            for (int kx = 0; kx < 3; ++kx) {
              const int ix = x + kx - 1;
              if (ix < 0 || ix >= w) continue;
              s += static_cast<double>(
                       conv_w[w_base + static_cast<size_t>(ky * 3 + kx)]) *
                   static_cast<double>(
                       input[static_cast<size_t>((ic * h + iy) * w + ix)]);
            }
          }
        }
        if (s > 0.0) acc += s;
      }
    }
    pooled[oc] = static_cast<float>(acc / static_cast<double>(hw));
  }

  std::vector<float> logits(4, 0.0f);
  for (int o = 0; o < 4; ++o) {
    double v = fc_b[o];
    for (int i = 0; i < 4; ++i) {
      v += static_cast<double>(fc_w[o * 4 + i]) *
           static_cast<double>(pooled[i]);
    }
    logits[static_cast<size_t>(o)] = static_cast<float>(v);
  }
  return logits;
}

lmflow::Packet MakeFloatBufferPacket(const std::vector<float>& data,
                                     const std::vector<int64_t>& shape,
                                     int64_t ts_us, int64_t frame_idx) {
  LMFlowBuffer buf{};
  lmflow::Packet pkt = lmflow::Packet::NewBuffer(
      static_cast<uint32_t>(shape.size()), shape.data(), LMFLOW_DTYPE_F32, &buf);
  if (!pkt.IsEmpty() && buf.data && !data.empty()) {
    std::memcpy(buf.data, data.data(), data.size() * sizeof(float));
  }
  pkt.At(ts_us);
  pkt.SetMetadata("frame_index", frame_idx);
  return pkt;
}

void TestKernelRunnerParityAndEdgeCases(const std::string& param_path,
                                        const std::string& bin_path) {
  lmflow::KernelRunner runner("NcnnInfer", 1, 1);
  const std::string opts = "{\"param_path\":\"" + param_path +
                           "\",\"bin_path\":\"" + bin_path +
                           "\",\"input_name\":\"in0\",\"output_name\":\"out0\","
                           "\"num_threads\":2,\"use_vulkan\":false}";
  CHECK(runner.set_options_json(opts.c_str()).ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());

  double max_abs_err = 0.0;
  for (int f = 0; f < 6; ++f) {
    const int64_t ts = static_cast<int64_t>(f) * 33333;
    const std::vector<float> frame = MakeSyntheticFrame(f, 3, 16, 16);
    const std::vector<float> expected = TinyReferenceForward(frame, 16, 16);
    const std::vector<int64_t> shape =
        (f % 2 == 0) ? std::vector<int64_t>{3, 16, 16}
                     : std::vector<int64_t>{1, 3, 16, 16};
    CHECK(runner.add_input(0, MakeFloatBufferPacket(frame, shape, ts, f)).ok());
    CHECK(runner.process(ts).ok());

    auto out = runner.try_next(0);
    CHECK(out.has_value());
    if (out) {
      CHECK(out->Timestamp() == ts);
      LMFlowBuffer obuf{};
      CHECK(out->AsBuffer(&obuf));
      CHECK(obuf.dtype == LMFLOW_DTYPE_F32);
      CHECK(obuf.ndim == 1);
      CHECK(obuf.shape[0] == 4);
      const auto* got = static_cast<const float*>(obuf.data);
      for (int k = 0; k < 4; ++k) {
        const double err = std::fabs(static_cast<double>(got[k]) -
                                     static_cast<double>(expected[k]));
        if (err > max_abs_err) max_abs_err = err;
      }

      const char* backend = nullptr;
      int64_t loads = 0;
      int64_t fidx = -1;
      CHECK(out->Metadata("ncnn.backend", &backend) && backend &&
            std::string(backend) == "cpu");
      CHECK(out->Metadata("ncnn.model_loads", &loads) && loads == 1);
      CHECK(out->Metadata("frame_index", &fidx) && fidx == f);
    }
  }
  CHECK(max_abs_err < 1e-5);
  std::cout << "[PASS] KernelRunner NcnnInfer 3D/4D parity (max_abs_err="
            << max_abs_err << ")" << std::endl;

  // Reject wrong dtype (U8) cleanly.
  {
    const int64_t shape[3] = {3, 16, 16};
    LMFlowBuffer u8buf{};
    lmflow::Packet bad_pkt =
        lmflow::Packet::NewBuffer(3, shape, LMFLOW_DTYPE_U8, &u8buf);
    bad_pkt.At(999999);
    CHECK(runner.add_input(0, std::move(bad_pkt)).ok());
    CHECK(!runner.process(999999).ok());
  }

  // Reject batch > 1 cleanly.
  {
    const std::vector<float> big(2 * 3 * 16 * 16, 0.5f);
    CHECK(runner
              .add_input(0, MakeFloatBufferPacket(big, {2, 3, 16, 16}, 1000001,
                                                  99))
              .ok());
    CHECK(!runner.process(1000001).ok());
  }

  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());

  // Reject nonexistent model paths cleanly.
  {
    lmflow::KernelRunner bad("NcnnInfer", 1, 1);
    CHECK(bad.set_options_json("{\"param_path\":\"/nonexistent/a.param\","
                               "\"bin_path\":\"/nonexistent/a.bin\"}")
              .ok());
    CHECK(!bad.initialize().ok());
  }

  // Vulkan fallback option succeeds cleanly whether or not GPU is present.
  {
    lmflow::KernelRunner vk("NcnnInfer", 1, 1);
    const std::string vk_opts =
        "{\"param_path\":\"" + param_path + "\",\"bin_path\":\"" + bin_path +
        "\",\"use_vulkan\":true,\"vulkan_fallback_cpu\":true}";
    CHECK(vk.set_options_json(vk_opts.c_str()).ok());
    CHECK(vk.initialize().ok());
    CHECK(vk.shutdown().ok());
    std::cout << "[PASS] Vulkan auto-selection / CPU fallback" << std::endl;
  }
}

void TestGraphResetReusesModelWeights(const std::string& param_path,
                                      const std::string& bin_path) {
  const std::filesystem::path out_file =
      std::filesystem::temp_directory_path() / "lmflow_ncnn_graph_reset.jsonl";
  std::error_code ec;
  std::filesystem::remove(out_file, ec);

  const std::string yaml =
      "executors:\n"
      "  - name: infer_pool\n"
      "    type: ThreadPoolExecutor\n"
      "    num_threads: 2\n"
      "nodes:\n"
      "  - name: src\n"
      "    kernel: SyntheticTensorSource\n"
      "    options:\n"
      "      num_frames: 6\n"
      "      channels: 3\n"
      "      height: 16\n"
      "      width: 16\n"
      "    output_ports: [tensors]\n"
      "  - name: infer\n"
      "    kernel: NcnnInfer\n"
      "    executor: infer_pool\n"
      "    max_in_flight: 2\n"
      "    options:\n"
      "      param_path: \"" + param_path + "\"\n"
      "      bin_path: \"" + bin_path + "\"\n"
      "      input_name: in0\n"
      "      output_name: out0\n"
      "      num_threads: 2\n"
      "    input_ports: [tensors]\n"
      "    output_ports: [logits]\n"
      "  - name: classify\n"
      "    kernel: TopKClassify\n"
      "    options:\n"
      "      output_path: \"" + out_file.generic_string() + "\"\n"
      "    input_ports: [logits]\n"
      "    output_ports: [results]\n"
      "  - name: sink\n"
      "    kernel: SinkKernel\n"
      "    input_ports: [results]\n";

  std::unique_ptr<LMFlowGraph, decltype(&lmflow_graph_free)> g(
      lmflow_graph_new(), &lmflow_graph_free);
  CHECK(g != nullptr);
  CHECK(lmflow_graph_init_from_yaml(g.get(), yaml.c_str()) == LMFLOW_OK);

  auto read_lines = [&]() {
    std::vector<std::string> res;
    std::ifstream in(out_file);
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty()) res.push_back(line);
    }
    return res;
  };

  // Run 1: weights loaded once during Initialize.
  CHECK(lmflow_graph_start(g.get()) == LMFLOW_OK);
  CHECK(lmflow_graph_wait_done(g.get()) == LMFLOW_OK);
  CHECK(lmflow_graph_counter_value(g.get(), "ncnn.model_loads") == 1);
  CHECK(lmflow_graph_counter_value(g.get(), "ncnn.inferences") == 6);
  CHECK(lmflow_graph_counter_value(g.get(), "ncnn.classified") == 6);
  const std::vector<std::string> run1_lines = read_lines();
  CHECK(run1_lines.size() == 6);
  for (const auto& s : run1_lines) {
    CHECK(s.find("\"model_loads\":1") != std::string::npos);
  }

  // Run 2 after lmflow_graph_reset: ZERO duplicate model load!
  CHECK(lmflow_graph_reset(g.get()) == LMFLOW_OK);
  CHECK(lmflow_graph_start(g.get()) == LMFLOW_OK);
  CHECK(lmflow_graph_wait_done(g.get()) == LMFLOW_OK);
  CHECK(lmflow_graph_counter_value(g.get(), "ncnn.model_loads") == 0);
  CHECK(lmflow_graph_counter_value(g.get(), "ncnn.inferences") == 6);
  CHECK(lmflow_graph_counter_value(g.get(), "ncnn.classified") == 6);
  const std::vector<std::string> run2_lines = read_lines();
  CHECK(run2_lines.size() == 6);
  for (const auto& s : run2_lines) {
    CHECK(s.find("\"model_loads\":1") != std::string::npos);
  }

  // Compare run1 vs run2 frame outputs (ignoring timing field).
  auto strip_ms = [](const std::string& s) {
    const auto pos = s.find(",\"infer_ms\":");
    return (pos == std::string::npos) ? s : s.substr(0, pos);
  };
  CHECK(run1_lines.size() == run2_lines.size());
  for (size_t i = 0; i < run1_lines.size(); ++i) {
    CHECK(strip_ms(run1_lines[i]) == strip_ms(run2_lines[i]));
  }

  std::filesystem::remove(out_file, ec);
  std::cout << "[PASS] Graph::reset() model reuse + max_in_flight=2 parity "
               "(run1 loads=1, run2 loads=0, total inferences=12)"
            << std::endl;
}

#if LMFLOW_NCNN_HAS_GPU_BUFFER
void TestGpuBufferZeroCopyInputParity(const std::string& param_path,
                                      const std::string& bin_path) {
  lmflow::gpu::RegisterType();
  lmflow::KernelRunner runner("NcnnInfer", 1, 1);
  const std::string opts = std::string(R"({"param_path":")") + param_path +
                           R"(","bin_path":")" + bin_path +
                           R"(","num_threads":2,"keep_batch_dim":true})";
  CHECK(runner.set_options_json(opts.c_str()).ok());
  CHECK(runner.initialize().ok());
  CHECK(runner.begin_run().ok());

  constexpr int kC = 3;
  constexpr int kH = 16;
  constexpr int kW = 16;
  struct MockGpuOwner {
    std::vector<float> data;
    std::atomic<int> sync_waits{0};
    std::atomic<int> map_calls{0};
    std::atomic<int> unmap_calls{0};
  };
  auto owner = std::make_shared<MockGpuOwner>();
  owner->data = MakeSyntheticFrame(2, kC, kH, kW);

  LMFlowGpuBuffer desc = lmflow::gpu::MakeDescriptor();
  desc.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
  desc.memory_space = LMFLOW_GPU_MEMORY_UNIFIED;
  desc.format = LMFLOW_GPU_FORMAT_TENSOR;
  desc.width = kW;
  desc.height = kH;
  desc.channels = kC;
  const int64_t shape[4] = {1, kC, kH, kW};
  lmflow::gpu::SetTensorShape(desc, 4, shape, LMFLOW_DTYPE_F32,
                              LMFLOW_GPU_LAYOUT_NCHW);
  desc.handle.host_buffer.ptr = owner->data.data();
  desc.handle.host_buffer.size = desc.byte_size;
  desc.owner_ctx = owner.get();
  desc.sync.kind = LMFLOW_GPU_SYNC_CALLBACK;
  desc.sync.sync_ctx = owner.get();
  desc.sync.wait_fn = [](void* ctx, uint64_t) -> int {
    static_cast<MockGpuOwner*>(ctx)->sync_waits.fetch_add(1);
    return LMFLOW_OK;
  };
  desc.host_map = [](void* ctx, void** out_ptr, size_t* out_bytes) -> int {
    auto* o = static_cast<MockGpuOwner*>(ctx);
    o->map_calls.fetch_add(1);
    *out_ptr = o->data.data();
    *out_bytes = o->data.size() * sizeof(float);
    return LMFLOW_OK;
  };
  desc.host_unmap = [](void* ctx, void*) {
    auto* o = static_cast<MockGpuOwner*>(ctx);
    o->unmap_calls.fetch_add(1);
  };

  auto pkt = lmflow::gpu::MakePacket(desc, owner);
  CHECK(!pkt.IsEmpty());
  pkt.SetMetadata("frame_index", int64_t{2});
  CHECK(runner.add_input(0, std::move(pkt)).ok());
  CHECK(runner.process(200).ok());

  auto out = runner.try_next(0);
  CHECK(out.has_value());
  CHECK(owner->sync_waits.load() == 1);
  CHECK(owner->map_calls.load() == 1);
  CHECK(owner->unmap_calls.load() == 1);

  const char* src = nullptr;
  CHECK(out->Metadata("ncnn.input_source", &src) && src != nullptr);
  CHECK(std::string(src) == "gpu_host_map");

  LMFlowBuffer out_buf{};
  CHECK(out->AsBuffer(&out_buf));
  CHECK(out_buf.ndim == 2 && out_buf.shape[0] == 1 && out_buf.shape[1] == 4);
  const auto ref = TinyReferenceForward(owner->data, kH, kW);
  const auto* got = static_cast<const float*>(out_buf.data);
  float max_err = 0.0f;
  for (int i = 0; i < 4; ++i) {
    max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
  }
  CHECK(max_err < 1e-4f);

  // Reject wrong dtype GpuBuffer (U8).
  auto dummy = std::make_shared<std::vector<uint8_t>>(
      static_cast<size_t>(kC * kH * kW), 1);
  LMFlowGpuBuffer bad = lmflow::gpu::MakeDescriptor();
  bad.handle_kind = LMFLOW_GPU_HANDLE_HOST_BUFFER;
  bad.memory_space = LMFLOW_GPU_MEMORY_HOST_PINNED;
  bad.format = LMFLOW_GPU_FORMAT_RGB8;
  bad.dtype = LMFLOW_DTYPE_U8;
  bad.width = kW;
  bad.height = kH;
  bad.channels = kC;
  bad.byte_size = dummy->size();
  bad.host_ptr = dummy->data();
  bad.handle.host_buffer.ptr = dummy->data();
  bad.handle.host_buffer.size = dummy->size();
  CHECK(runner.add_input(0, lmflow::gpu::MakePacket(bad, dummy)).ok());
  CHECK(!runner.process(201).ok());

  CHECK(runner.end_run().ok());
  CHECK(runner.shutdown().ok());
  std::cout << "[PASS] LMFlowGpuBuffer zero-copy NcnnInfer input parity "
               "(sync_waits=1, max_err="
            << max_err << ", source=" << src << ")" << std::endl;
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: ncnn_plugin_test <param_path> <bin_path>" << std::endl;
    return 2;
  }
  const std::string param_path = std::filesystem::path(argv[1]).generic_string();
  const std::string bin_path = std::filesystem::path(argv[2]).generic_string();

  TestKernelRunnerParityAndEdgeCases(param_path, bin_path);
  TestGraphResetReusesModelWeights(param_path, bin_path);
#if LMFLOW_NCNN_HAS_GPU_BUFFER
  TestGpuBufferZeroCopyInputParity(param_path, bin_path);
#endif

  if (g_failures > 0) {
    std::cerr << "ncnn_plugin_test: " << g_failures << " failure(s)"
              << std::endl;
    return 1;
  }
  std::cout << "ncnn_plugin_test: ALL PASSED" << std::endl;
  return 0;
}
