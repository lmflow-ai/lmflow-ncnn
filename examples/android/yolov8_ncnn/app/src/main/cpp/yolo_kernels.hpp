#pragma once

#include <string>

namespace lmflow_yolov8 {

// Idempotently registers YoloPreprocessKernel, lmflow-ncnn's NcnnInfer, and YoloDecodeKernel.
void RegisterYoloVisionKernels();

// Returns the selected physical Vulkan GPU device name, or "none" if unavailable.
std::string GetVulkanDeviceSummary();

}  // namespace lmflow_yolov8
