/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COLL_CUSTOM_ALLGATHER_OPBASE_EXECUTOR_H
#define COLL_CUSTOM_ALLGATHER_OPBASE_EXECUTOR_H
#include "coll_native_executor_base.h"
namespace hccl {
class CollCustomAllGatherMeshOpbaseExecutor : public CollNativeExecutorBase {
public:
    explicit CollCustomAllGatherMeshOpbaseExecutor(const HcclDispatcher dispatcher, std::unique_ptr<TopoMatcher> &topoMatcher);
    ~CollCustomAllGatherMeshOpbaseExecutor() = default;

private:
    /* *************** 资源计算 *************** */
    HcclResult CalcStreamNum(u32& streamNum) override;
    HcclResult CalcNotifyNum(u32 streamNum, u32 &notifyNum) override;
    HcclResult CalcCommInfo(std::vector<LevelNSubCommTransport>& opTransport) override;
    HcclResult BuildResourceRequest(u64 scratchMemSize, u32 streamNum, u32 notifyNum, bool needAivBuffer,
        std::vector<LevelNSubCommTransport>& opTransport, AlgResourceRequest& resourceRequest) override;
    HcclResult CalcResRequest(const OpParam& param, AlgResourceRequest& resourceRequest) override;

    /* *************** 算法编排 *************** */
    u64 CalcLoopMaxCount(const u64 cclBuffSize, const u32 unitSize);
    HcclResult KernelRun(const OpParam &param, ExecMem &execMem) override;
    HcclResult Orchestrate(OpParam& param, AlgResourceResponse& algRes) override;
    HcclResult RunLoop(OpParam &param, AlgResourceResponse &algRes) override;

    bool DMAReduceFlag_{false}; // 是否DMA消减的标志
};

} // namespace hccl

#endif