#pragma once

namespace lmflow_ncnn {

// Register NcnnInfer, SyntheticTensorSource, and TopKClassify with the linked
// LMFlow static core (for mobile / Android / embedded static integration).
void RegisterNcnnKernels();

}  // namespace lmflow_ncnn
