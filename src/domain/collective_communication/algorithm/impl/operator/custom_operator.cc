#include "custom_operator.h"

namespace hccl {
CustomOperator::CustomOperator(AlgConfigurator *algConfigurator,
                               CCLBufferManager &cclBufferManager,
                               HcclDispatcher dispatcher,
                               std::unique_ptr<TopoMatcher> &topoMatcher)
    : CollAlgOperator(algConfigurator, cclBufferManager, dispatcher,
                      topoMatcher, HcclCMDType::HCCL_CMD_INVALID) {}

CustomOperator::~CustomOperator() {}

HcclResult CustomOperator::SelectAlg(const std::string &tag,
                                     const OpParam &param, std::string &algName,
                                     std::string &newTag) {
  std::cout << "Hit custom alg, tag: " << tag << std::endl;
  LOG_FUNC(HCCL, HCCL_LOG_WARN, "Hit custom alg");
  algName = "CustomExecutor";
  return HCCL_SUCCESS;
}
} // namespace hccl
