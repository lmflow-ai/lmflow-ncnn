#include <lmflow/plugin.hpp>

#include "ncnn_infer.hpp"
#include "synthetic_tensor_source.hpp"
#include "topk_classify.hpp"

namespace lmflow_ncnn {

LMFLOW_REGISTER_KERNEL_AS(NcnnInferKernel, "NcnnInfer");
LMFLOW_REGISTER_KERNEL_AS(SyntheticTensorSourceKernel, "SyntheticTensorSource");
LMFLOW_REGISTER_KERNEL_AS(TopKClassifyKernel, "TopKClassify");

}  // namespace lmflow_ncnn

LMFLOW_DEFINE_KERNEL_PLUGIN()
