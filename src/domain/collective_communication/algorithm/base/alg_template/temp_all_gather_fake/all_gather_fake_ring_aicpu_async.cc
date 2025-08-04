/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include "all_gather_fake_ring_aicpu_async.h"
#include "alg_template_register.h"
 
namespace hccl {
AllGatherFakeRingAsync::AllGatherFakeRingAsync(const HcclDispatcher dispatcher) : AllGatherFakeRingAicpu(dispatcher)
{
}
 
AllGatherFakeRingAsync::~AllGatherFakeRingAsync()
{
}

HcclResult AllGatherFakeRingAsync::WriteSync(
    struct Transport::Buffer &remoteBuf, struct Transport::Buffer &localBuf, Stream &stream)
{
    // A3场景level2是RDMA
    HCCL_DEBUG("AllGatherFakeRingAsync::Level2Sync apply the WriteAsync");
    CHK_RET(linkRight_->WriteAsync(remoteBuf, localBuf, stream));
    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE(TemplateType::TEMPLATE_ALL_GATHER_FAKE_RING_LEVEL2, AllGatherFakeRingAsync);
}  // namespace hccl