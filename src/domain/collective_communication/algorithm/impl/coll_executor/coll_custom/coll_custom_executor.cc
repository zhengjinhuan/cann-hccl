#include "coll_custom_executor.h"

namespace hccl {

CollCustomExecutor::CollCustomExecutor(
    const HcclDispatcher dispatcher, std::unique_ptr<TopoMatcher> &topoMatcher)
    : CollCommExecutor(dispatcher, topoMatcher) {}

HcclResult CollCustomExecutor::Orchestrate(OpParam &param,
                                           AlgResourceResponse &algRes) {
  std::cout << "Hit orchestrate" << std::endl;
  return HCCL_SUCCESS;
}

REGISTER_EXEC("CustomExecutor", CustomExecutor, CollCustomExecutor);

} // namespace hccl
