/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#ifndef ALL_GATHER_FAKE_RING_AICPU_PUB_H
#define ALL_GATHER_FAKE_RING_AICPU_PUB_H
 
#include "alg_template_base_pub.h"
 
namespace hccl {
class AllGatherFakeRingAicpu : public AlgTemplateBase {
public:
    explicit AllGatherFakeRingAicpu(const HcclDispatcher dispatcher);
 
    ~AllGatherFakeRingAicpu() override;
 
    HcclResult RunAsync(const u32 rank, const u32 rankSize, const std::vector<LINK> &links) override;
 
protected:
    // 获取向该rank往前的第i个rank
    inline u32 ForwordRank(u32 rank, u32 rankSize, u32 preNum) const
    {
        return (rank + rankSize - preNum) % rankSize;
    }
    virtual HcclResult RunAllGather(u32 rank, u32 rankSize, const std::vector<Slice> &outputSlices);
    virtual HcclResult WriteSync(
        struct Transport::Buffer &remoteBuf, struct Transport::Buffer &localBuf, Stream &stream);
 
    // 迭代6新增加
    std::shared_ptr<Transport> linkLeft_;
    std::shared_ptr<Transport> linkRight_;
};
}  // namespace hccl
 
#endif /* ALL_GATHER_FAKE_RING_AICPU_PUB_H */