#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>

#include <lmflow/flow.hpp>

namespace lmflow_yolov8 {

enum class SubmitStatus : int32_t {
  kAccepted = 0,
  kDropped = 1,
  kNotAdopted = 2,
};

struct EngineStats {
  uint64_t session_count = 0;
  uint64_t submitted_frames = 0;
  uint64_t ingress_drops = 0;
  uint64_t poller_drops = 0;
  uint64_t total_queued = 0;
  int64_t active_leases = 0;
  double preprocess_avg_us = 0.0;
  double infer_avg_us = 0.0;
  int64_t infer_max_us = 0;
  double postprocess_avg_us = 0.0;
  uint64_t processed = 0;
};

struct PolledResult {
  bool has_result = false;
  std::string detections_json;
  EngineStats stats;
};

class YoloEngine {
 public:
  static std::unique_ptr<YoloEngine> Create(const std::string& yaml, std::string* error_out);
  ~YoloEngine();

  YoloEngine(const YoloEngine&) = delete;
  YoloEngine& operator=(const YoloEngine&) = delete;

  std::shared_ptr<std::atomic<int64_t>> active_leases() const { return active_leases_; }

  SubmitStatus SubmitZeroCopyFrame(
      const LMFlowBuffer& buffer,
      int64_t timestamp_us,
      int32_t rotation_deg,
      bool mirror_h,
      LMFlowBufferReleaseFn release_fn,
      void* user_data);

  bool Pause(int64_t timeout_ms = 2000);
  bool Resume(std::string* error_out = nullptr);
  PolledResult PollLatest();
  bool IsRunning() const { return accepting_.load(std::memory_order_acquire); }

  static std::string BuildTelemetryJson(const PolledResult& result);

 private:
  enum class State { kRunning, kPaused, kDestroyed };

  YoloEngine() = default;
  int64_t NextMonotonicTimestampUs(int64_t requested_us);
  void DrainPollersLocked();
  EngineStats SnapshotStatsLocked() const;

  mutable std::shared_mutex lifecycle_mu_;
  State state_ = State::kPaused;
  std::atomic<bool> accepting_{false};

  LMFlowGraph* graph_ = nullptr;
  LMFlowInput* input_ = nullptr;
  LMFlowPoller* det_poller_ = nullptr;

  std::shared_ptr<std::atomic<int64_t>> active_leases_ =
      std::make_shared<std::atomic<int64_t>>(0);

  std::atomic<int64_t> last_ts_us_{-1};
  std::atomic<uint64_t> session_count_{0};
  std::atomic<uint64_t> submitted_frames_{0};
  std::atomic<uint64_t> ingress_drops_{0};
};

}  // namespace lmflow_yolov8
