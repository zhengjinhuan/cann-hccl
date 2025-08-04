/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include "all_gather_fake_ring_aicpu.h"
#include "alg_template_register.h"
 
namespace hccl {
AllGatherFakeRingAicpu::AllGatherFakeRingAicpu(const HcclDispatcher dispatcher) : ExecutorBase(dispatcher)
{
}
 
AllGatherFakeRingAicpu::~AllGatherFakeRingAicpu()
{
}
 
// 服务器间allgather的入口函数
HcclResult AllGatherFakeRingAicpu::RunAsync(const u32 rank, const u32 rankSize, const std::vector<LINK> &links)
{
    CHK_SMART_PTR_NULL(dispatcher_);
    CHK_PTR_NULL(stream_.ptr());
    HCCL_DEBUG("AllGatherFakeRingAicpu run_async rank[%u] ranksize[%u] inputMem[%p] outputMem[%p] count[%llu]", \
              rank, rankSize, inputMem_.ptr(), outputMem_.ptr(), count_);
 
    if (rankSize == 1) {
        if (inputMem_ != outputMem_) {
            CHK_RET(HcclD2DMemcpyAsync(dispatcher_, outputMem_, inputMem_, stream_));
        }
        return HCCL_SUCCESS;
    }
 
    // 获取ring algorithm所需的通信连接
    u32 ringPrevRank = (rank + rankSize - 1) % rankSize;
    u32 ringNextRank = (rank + 1) % rankSize;
    HCCL_DEBUG("[AllGatherFakeRingAicpu][RunAsync]rank[%u] linkSize[%zu] rankSize[%u] ringPrevRank[%u] ringNextRank[%u]",
        rank, links.size(), rankSize, ringPrevRank, ringNextRank);
    if (links.size() < rankSize) {
        HCCL_ERROR("[AllGatherFakeRingAicpu][RunAsync]rank[%u] linkSize[%zu] is less than rankSize[%u]", rank, links.size(), rankSize);
        return HCCL_E_INTERNAL;
    }
 
    linkLeft_ = links[ringPrevRank];
    CHK_SMART_PTR_NULL(linkLeft_);
 
    linkRight_ = links[ringNextRank];
    CHK_SMART_PTR_NULL(linkRight_);
 
    u32 unitSize = DataUnitSize(dataType_);
    if (unitSize == 0) {
        HCCL_ERROR("[AllGatherFakeRingAicpu][RunAsync]unitSize is zero");
        return HCCL_E_INTERNAL;
    }
 
    std::vector<Slice> inputSlices(slices_);
    if (slices_.size() == 0) {
        slices_.resize(rankSize);
        inputSlices.resize(rankSize);
 
        u64 sliceSize = count_ * unitSize;
        for (u32 i = 0; i < rankSize; i++) {
            slices_[i].size = sliceSize;
            slices_[i].offset = sliceSize * i;
            inputSlices[i].size = sliceSize;
            inputSlices[i].offset = (inputMem_.size() < outputMem_.size()) ? 0 : (sliceSize * i);
            HCCL_DEBUG("rank[%u], slices[%u].offset=%llu, slices[%u].size=%llu", \
                       rank, i, slices_[i].offset, i, slices_[i].size);
        }
    }
 
    // 双buffer下, 先将input拷贝到output的合适位置
    if (inputMem_ != outputMem_) {
        DeviceMem dst = outputMem_.range(slices_[rank].offset, slices_[rank].size);
        DeviceMem src = inputMem_.range(inputSlices[rank].offset, inputSlices[rank].size);
        CHK_RET(HcclD2DMemcpyAsync(dispatcher_, dst, src, stream_));
    }
 
    // 运行all-gather, ring算法
    HCCL_DEBUG("RunAllGather starts. rank [%u], rankSize [%u], nicRankList_.size() [%zu]",
        rank, rankSize, nicRankList_.size());
    CHK_RET(RunAllGather(rank, rankSize, slices_));
    HCCL_DEBUG("[RunAsync] barrierSwitchOn_ [%d] ", barrierSwitchOn_);
    if (barrierSwitchOn_) {
        // 执行barrier，保证数据收发完成
        CHK_RET(ExecuteAicpuBarrier(linkLeft_, linkRight_));
    }
 
    HCCL_INFO("AllGatherFakeRingAicpu finished: rank[%u] end", rank);
    return HCCL_SUCCESS;
}

HcclResult AllGatherFakeRingAicpu::WriteSync(
    struct Transport::Buffer &remoteBuf, struct Transport::Buffer &localBuf, Stream &stream)
{
    // A3场景level1是SDMA
    HCCL_DEBUG("AllGatherFakeRingAicpu::Level1Sync apply the WriteSync");
    CHK_RET(linkRight_->WriteSync(remoteBuf, localBuf, stream));
    return HCCL_SUCCESS;
}

HcclResult AllGatherFakeRingAicpu::RunAllGather(u32 rank, u32 rankSize, const std::vector<Slice> &outputSlices)
{
    HCCL_DEBUG("AllGatherFakeRingAicpu::RunAllGather starts: rank[%u] end", rank);
    if (outputSlices.size() < rankSize || outputSlices.size() > rankSize) {
        HCCL_ERROR("[AllGather]rank[%u] outputSlices.size() [%zu] is not equal to rankSize [%u]",
            rank, outputSlices.size(), rankSize);
        return HCCL_E_INTERNAL;
    }
 
    // 首次传输，将本rank的数据发送到下游
    u32 txSliceIndex = rank;
    for (u32 i = 0; i < rankSize - 1; i++) {
        HCCL_DEBUG("rank[%u] i[%u] rankSize[%u] txSliceIndex[%u] outputSlices.size()[%zu]",
            rank, i, rankSize, txSliceIndex, outputSlices.size());
 
        CHK_RET(linkLeft_->PostReady(stream_));
        CHK_RET(linkRight_->WaitReady(stream_));
 
        Slice txSlice = outputSlices[txSliceIndex];
        DeviceMem srcMem = outputMem_.range(txSlice.offset, txSlice.size);
        HCCL_DEBUG("tx srcMem[%p] offset[%llu] size[%llu] baseOffset_[%llu]",
            srcMem.ptr(), txSlice.offset, txSlice.size, baseOffset_);
 
        struct hccl::Transport::Buffer localBuf;
        localBuf.addr = static_cast<u8 *>(outputMem_.ptr()) + txSlice.offset;
        localBuf.size = txSlice.size;
 
        void *dstMemPtr = nullptr;
        CHK_RET(linkRight_->GetRemoteMem(UserMemType::OUTPUT_MEM, &dstMemPtr));
        struct hccl::Transport::Buffer remoteBuf;
        remoteBuf.addr = static_cast<u8 *>(dstMemPtr) + txSlice.offset + baseOffset_;
        remoteBuf.size = txSlice.size;
        // A3场景level1的链路类型是P2P
        CHK_RET(WriteSync(remoteBuf, localBuf, stream_));
        CHK_RET(linkRight_->PostFin(stream_));
        CHK_RET(linkLeft_->WaitFin(stream_));
        // 更新下一轮的txSliceIndex
        txSliceIndex = ForwordRank(txSliceIndex, rankSize, 1);
    }
    return HCCL_SUCCESS;
}
REGISTER_TEMPLATE(TemplateType::TEMPLATE_ALL_GATHER_FAKE_RING_LEVEL1, AllGatherFakeRingAicpu);
}  // namespace hccl