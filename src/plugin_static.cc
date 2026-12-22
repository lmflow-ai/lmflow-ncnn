#include <lmflow/flow.hpp>

#include "ncnn_infer.hpp"
#include "synthetic_tensor_source.hpp"
#include "topk_classify.hpp"

namespace lmflow_ncnn {

// Explicit static registration hook for mobile / Android / embedded targets
// that statically link liblmflow_ncnn_static.a alongside liblmflow_core.a.
void RegisterNcnnKernels() {
  static const bool registered = []() {
    lmflow::RegisterKernel<NcnnInferKernel>("NcnnInfer");
    lmflow::RegisterKernel<SyntheticTensorSourceKernel>(
        "SyntheticTensorSource");
    lmflow::RegisterKernel<TopKClassifyKernel>("TopKClassify");
    return true;
  }();
  (void)registered;
}

}  // namespace lmflow_ncnn
