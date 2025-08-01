/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COLL_CUSTOM_MEDIUM_ALLREDUCE_MESH_EXECUTOR_H
#define COLL_CUSTOM_MEDIUM_ALLREDUCE_MESH_EXECUTOR_H

#include "coll_comm_executor.h"

namespace hccl {
class CollCustomMediumAllReduceMeshExecutor : public CollCommExecutor {
public:
    CollCustomMediumAllReduceMeshExecutor(const HcclDispatcher dispatcher, std::unique_ptr<TopoMatcher> &topoMatcher);
    ~CollCustomMediumAllReduceMeshExecutor() = default;

private:
    /* *************** 资源计算 *************** */
    HcclResult CalcScratchMemSize(u64 &scratchMemSize) override;
    HcclResult CalcStreamNum(u32 &streamNum) override;
    HcclResult CalcNotifyNum(u32 streamNum, u32 &notifyNum) override;
    HcclResult CalcCommInfo(std::vector<LevelNSubCommTransport> &opTransport) override;
    u64 CalcLoopMaxCount(const u64 cclBuffSize, const u32 unitSize);

    /* *************** 算法编排 *************** */
    HcclResult Orchestrate(OpParam &param, AlgResourceResponse &algRes);
    HcclResult KernelRun(const OpParam &param, ExecMem &execMem) override;
};
} // namespace hccl

#endif
