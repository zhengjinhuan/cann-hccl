/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "custom_all_gather_operator.h"
#include "device_capacity.h"
#include "rank_consistentcy_checker.h"
#include "executor_impl.h"
#include "coll_alg_op_registry.h"
#include "hccl_aiv.h"
#include "coll_alg_exec_registry.h"

namespace hccl {
CustomAllGatherOperator::CustomAllGatherOperator(AlgConfigurator* algConfigurator, CCLBufferManager &cclBufferManager,
    HcclDispatcher dispatcher, std::unique_ptr<TopoMatcher> &topoMatcher)
    : CollAlgOperator(algConfigurator, cclBufferManager, dispatcher, topoMatcher, HcclCMDType::HCCL_CMD_ALLGATHER)
{
}

CustomAllGatherOperator::~CustomAllGatherOperator()
{
}

HcclResult CustomAllGatherOperator::SelectAlg(const std::string& tag, const OpParam& param, std::string& algName,
                                        std::string& newTag)
{
    HcclTopoInfo topoInfo = topoMatcher_->GetTopoInfo();
    if (topoInfo.isSingleMeshAggregation == false) {
        return HCCL_E_PARA;
    }
    algName = "CustomAllGatherMeshOpbaseExecutor";

    newTag = tag + algName;
    HCCL_INFO("[SelectAlg] all_gather newTag is [%s]", newTag.c_str());
    return HCCL_SUCCESS;
}

HcclResult CustomAllGatherOperator::CalcResRequest(const std::string& algName, const OpParam& param,
    AlgResourceRequest& resourceRequest)
{
    if (executor_.get() == nullptr) {
        executor_ = CollAlgExecRegistry::Instance().GetAlgExec(algName, dispatcher_, topoMatcher_);
        CHK_PRT_RET(executor_.get() == nullptr,
            HCCL_ERROR("[CollAlgOperator][CalcResRequest]Fail to find executor for algName[%s]", algName.c_str()),
            HCCL_E_PARA);
        // CHK_RET(executor_->SetAlgType(algType_));
        CHK_RET(executor_->SetCCLInBuffer(cclBufferManager_.GetInCCLbufferSize()));
    }
    return executor_->CalcResRequest(param, resourceRequest);
}

REGISTER_CUSTOM_OP(HcclCustomOpType::HCCL_CUSTOM_OP_ALLGATHER, CustomAllGather, CustomAllGatherOperator);

}