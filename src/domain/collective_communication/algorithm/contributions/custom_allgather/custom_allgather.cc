/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_base.h"
#include <algorithm>
#include <future>
#include <map>
#include <string>
#include <hccl/hccl_types.h>

#include "hccl/base.h"
#include "contirbute.h"

using namespace std;
using namespace hccl;

HcclResult HcclCustomAllGather(void *sendBuf, void *recvBuf, uint64_t sendCount, HcclDataType dataType,
                         HcclComm comm, aclrtStream stream)
{

    CHK_PRT_RET(sendCount == 0, HCCL_WARNING("input sendCount is 0, return HcclAllGather success"), HCCL_SUCCESS);
    // 入参合法性校验
    RPT_INPUT_ERR(comm == nullptr, "EI0003", std::vector<std::string>({"ccl_op", "parameter", "value", "tips"}),\
        std::vector<std::string>({"HcclAllGather", "comm", "nullptr", "please check comm"}));
    CHK_PTR_NULL(comm);
    RPT_INPUT_ERR(sendBuf == nullptr, "EI0003", std::vector<std::string>({"ccl_op", "parameter", "value", "tips"}),\
        std::vector<std::string>({"HcclAllGather", "sendBuf", "nullptr", "please check sendBuf"}));
    CHK_PTR_NULL(sendBuf);
    RPT_INPUT_ERR(recvBuf == nullptr, "EI0003", std::vector<std::string>({"ccl_op", "parameter", "value", "tips"}),\
        std::vector<std::string>({"HcclAllGather", "recvBuf", "nullptr", "please check recvBuf"}));
    CHK_PTR_NULL(recvBuf);

    // 同通信域同算子复用tag
    const std::string tag = "CustomAllGather";

    CHK_RET_AND_PRINT_IDE(SetWorkflowMode(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE), tag.c_str());

    HcclCustomOpType opType = HcclCustomOpType::HCCL_CUSTOM_OP_ALLGATHER;
    std::unique_ptr<CollAlgOperator> algOperator;
    CHK_RET(HcclGetCustomOp(comm, opType, algOperator));

    Stream streamObj(stream);
    u32 perDataSize = SIZE_TABLE[dataType];
    u64 totalSize = sendCount * perDataSize;

    uint32_t rankSize = 0;
    CHK_RET(HcclGetRankSize(comm, &rankSize));

    OpParam opParam;
    opParam.tag = tag;
    opParam.inputPtr = sendBuf;
    opParam.inputSize = totalSize;
    opParam.outputPtr = recvBuf;
    opParam.outputSize = totalSize * rankSize;
    opParam.stream = streamObj;

    // 是否有必要
    // opParam.DataDes.count = sendCount;
    // opParam.DataDes.dataType = dataType;
    // opParam.reduceType = HcclReduceOp::HCCL_REDUCE_RESERVED;
    // opParam.syncMode = SyncMode::DEFAULT_TIMEWAITSYNCMODE;
    // opParam.aicpuUnfoldMode = aicpuUnfoldMode;
    // opParam.opType = HcclCMDType::HCCL_CMD_ALLGATHER;

    // 算法选择
    std::string algName;
    std::string newTag;
    CHK_RET(algOperator->SelectAlg(tag, opParam, algName, newTag));

    // 资源创建
    AlgResourceRequest resRequest;
    CHK_RET(algOperator->CalcResRequest(algName, opParam, resRequest));
    AlgResourceResponse resResponse;
    CHK_RET(HcclCustomOpAllocAlgResource(comm, newTag, opParam, resRequest, resResponse));

    CHK_RET(algOperator->Orchestrate(algName, opParam, resResponse));

    return HCCL_SUCCESS;
}
