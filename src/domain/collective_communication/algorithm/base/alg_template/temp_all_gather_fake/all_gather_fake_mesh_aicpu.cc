/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "all_gather_fake_mesh_aicpu.h"
#include "alg_template_register.h"
 
namespace hccl {
AllGatherFakeMeshAicpu::AllGatherFakeMeshAicpu(const HcclDispatcher dispatcher)
    : AlgTemplateBase(dispatcher)
{}
 
AllGatherFakeMeshAicpu::~AllGatherFakeMeshAicpu() {}

HcclResult AllGatherFakeMeshAicpu::Prepare(std::vector<Stream> &meshStreams,
    std::vector<std::shared_ptr<LocalNotify>> &meshSignal, std::vector<std::shared_ptr<LocalNotify>> &meshSignalAux,
    u32 userRank, HcomCollOpInfo *opInfo, u32 interRank, u32 interRankSize)
{
    meshStreams_ = meshStreams;
    meshSignal_ = &meshSignal;
    meshSignalAux_ = &meshSignalAux;
    interRank_ = interRank;
    interRankSize_ = interRankSize;
    userRank_ = userRank;
    return HCCL_SUCCESS;
}
 
HcclResult AllGatherFakeMeshAicpu::RunAllGather(const std::vector<LINK> &links, const std::vector<Slice> &outputSlices,
    const std::vector<Slice> &inputSlices)
{
    HCCL_DEBUG("AllGatherFakeMeshAicpu::RunAllGather starts");
    for (u32 round = 1; round < interRankSize_; round++) {
        u32 dstRank = BackwardRank(interRank_, interRankSize_, round);
        Stream& subStream = (round == interRankSize_ - 1) ? stream_ : meshStreams_[round - 1];
        CHK_RET(links[dstRank]->PostReady(subStream));
        CHK_RET(links[dstRank]->WaitReady(subStream));
    }
 
    for (u32 round = 1; round < interRankSize_; round++) {
        u32 dstRank = BackwardRank(interRank_, interRankSize_, round);
        Stream& subStream = (round == interRankSize_ - 1) ? stream_ : meshStreams_[round - 1];
        profilerInput_.streamID = subStream.id();
        profilerInput_.planeID = round - 1;
        profilerInput_.step = HCCL_EXEC_STEP_NOT_SET;
 
        if (round == interRankSize_ - 1) {
            for (u32 signalIndex = 0; signalIndex < interRankSize_ - 2; signalIndex++) { // rankSize-2: stream num
                    CHK_RET(LocalNotify::Wait(subStream, dispatcher_, (*meshSignal_)[signalIndex], profilerInput_.stage));
            }
            for (u32 signalIndex = 0; signalIndex < interRankSize_ - 2; signalIndex++) { // rankSize-2: stream num
                CHK_RET(LocalNotify::Post(subStream, dispatcher_, (*meshSignalAux_)[signalIndex],
                    profilerInput_.stage));
            }
        } else {
            u32 signalIndex = round - 1;
            CHK_RET(LocalNotify::Post(subStream, dispatcher_, (*meshSignal_)[signalIndex],
                profilerInput_.stage));
            CHK_RET(LocalNotify::Wait(subStream, dispatcher_, (*meshSignalAux_)[signalIndex], profilerInput_.stage));
        }
        // 本rank要收数据
        void *srcMemPtr = nullptr;
        // 从对端的input内存拿数据，input==output也没有关系
        CHK_RET(links[dstRank]->GetRemoteMem(UserMemType::OUTPUT_MEM, &srcMemPtr));
        struct hccl::Transport::Buffer remoteBuf;
        remoteBuf.addr = static_cast<u8 *>(srcMemPtr) + baseOffset_ + inputSlices[dstRank].offset;
        remoteBuf.size = inputSlices[dstRank].size;
        struct hccl::Transport::Buffer localBuf;
        localBuf.addr = static_cast<u8 *>(outputMem_.ptr()) + outputSlices[dstRank].offset;
        localBuf.size = outputSlices[dstRank].size;
        CHK_RET(links[dstRank]->ReadSync(localBuf, remoteBuf, subStream));
        CHK_RET(links[dstRank]->PostFin(subStream));
        CHK_RET(links[dstRank]->WaitFin(subStream));
    }
    return HCCL_SUCCESS;
}
 
// allgather的入口函数
HcclResult AllGatherFakeMeshAicpu::RunAsync(const u32 rank, const u32 rankSize, const std::vector<LINK> &links)
{
    HcclResult ret = HCCL_SUCCESS;
    CHK_SMART_PTR_NULL(dispatcher_);
    CHK_PTR_NULL(stream_.ptr());
    HCCL_INFO("AllGatherFakeMeshAicpu run: rank[%u] totalrank[%u] inputMem[%p] outputMem[%p] count[%llu]", 
        rank, rankSize, inputMem_.ptr(), outputMem_.ptr(), count_);
 
    interRank_ = rank;
    interRankSize_ = rankSize;
 
    if (interRankSize_ == 1) {
        if (inputMem_ != outputMem_) {
            HCCL_DEBUG("rank[%u] mem copy async from input to output", rank);
            ret = HcclD2DMemcpyAsync(dispatcher_, outputMem_, inputMem_, stream_);
        }
        return ret;
    }
 
    if (links.size() < rankSize) {
        HCCL_ERROR("[AllGatherFakeMeshAicpu][RunAsync]rank[%u] linksize error", rank);
        return HCCL_E_INTERNAL;
    }
    u32 subStreamSize = interRankSize_ - 2; // 子流大小等于ranksize-2
    if (meshStreams_.size() < subStreamSize || (*meshSignal_).size() < subStreamSize ||
        (*meshSignalAux_).size() < subStreamSize) {
        HCCL_ERROR("[AllGatherFakeMeshAicpu][RunAsync]AllGatherFakeMeshAicpu stream size error: "
            "rank[%u] totalrank:%u substreamsize[%llu] signalsize[%llu], signal_aux size[%llu]",
            rank, rankSize, meshStreams_.size(), (*meshSignal_).size(), (*meshSignalAux_).size());
        return HCCL_E_PARA;
    }
 
    u32 unitSize = DataUnitSize(dataType_);
    if (unitSize == 0) {
        HCCL_ERROR("[AllGatherFakeMeshAicpu][RunAsync]rank[%u] Unit Data Size is zero", rank);
        return HCCL_E_INTERNAL;
    }
 
    std::vector<Slice> inputSlices(slices_);
    if (slices_.size() == 0) {
        slices_.resize(interRankSize_);
        inputSlices.resize(rankSize);
 
        // 生成std::vector<Slice> slices_
        u64 sliceSize = count_ * unitSize;
 
        for (u32 i = 0; i < interRankSize_; i++) {
            slices_[i].size = sliceSize;
            slices_[i].offset = (i * sliceSize);
 
            inputSlices[i].size = sliceSize;
            inputSlices[i].offset = (inputMem_.size() < outputMem_.size()) ? 0 : (sliceSize * i);
            HCCL_DEBUG("rank[%u], slices[%u].offset=%llu, slices[%u].size=%llu", rank, i, slices_[i].offset, i,
                slices_[i].size);
        }
    }
 
    for (u32 i = 0; i < interRankSize_; i++) {
        HCCL_DEBUG("[AllGatherFakeMeshAicpu][Outputslice]: size[%llu] offset[%llu]   inputslice: size[%llu]  offset[%llu]",
            slices_[i].size, slices_[i].offset, inputSlices[i].size, inputSlices[i].offset);
    }
 
    if (inputMem_ != outputMem_) {
        DeviceMem dst = outputMem_.range(slices_[rank].offset, slices_[rank].size);
        DeviceMem src = inputMem_.range(inputSlices[rank].offset, inputSlices[rank].size);
 
        HCCL_INFO("inputMem != outputMem: rank[%u] copy src[%p] offset[%llu] size[%llu] to dst[%p] offset[%llu]"
            "size[%llu]",
            rank, src.ptr(), inputSlices[rank].offset, inputSlices[rank].size, dst.ptr(), slices_[rank].offset,
            slices_[rank].size);
 
        // 拷贝到自身rank的output_mem
        CHK_RET(HcclD2DMemcpyAsync(dispatcher_, dst, src, stream_));
    }
 
    for (u32 streamIndex = 0; streamIndex < rankSize - 2; streamIndex++) { // rankSize-2: stream num
        HCCL_DEBUG("rank[%u] streamindex[%u] wait signalaux[%p]",
            rank, streamIndex, (*meshSignalAux_)[streamIndex]->ptr());
        CHK_RET(LocalNotify::Wait(meshStreams_[streamIndex], dispatcher_, (*meshSignalAux_)[streamIndex],
            profilerInput_.stage));
 
        HCCL_DEBUG("rank[%u] siganl_aux index[%u] signal record signalaux[%p]", rank, streamIndex,
            (*meshSignalAux_)[streamIndex]->ptr());
        CHK_RET(LocalNotify::Post(stream_, dispatcher_, (*meshSignalAux_)[streamIndex],
            profilerInput_.stage));
    }
 
    HCCL_DEBUG("RunAllGather starts: rank[%u]", rank);
    CHK_RET(RunAllGather(links, slices_, inputSlices));
 
    for (u32 streamIndex = 0; streamIndex < rankSize - 2; streamIndex++) { // rankSize - 2 stream num
        HCCL_DEBUG("rank[%u] streamindex[%u] wait signal[%p] ",
            rank, streamIndex, (*meshSignal_)[streamIndex]->ptr());
        CHK_RET(LocalNotify::Wait(stream_, dispatcher_, (*meshSignal_)[streamIndex], profilerInput_.stage));
 
        HCCL_DEBUG("rank[%u] streamindex[%u] record signal[%p]", rank, streamIndex, meshStreams_[streamIndex].ptr());
        CHK_RET(LocalNotify::Post(meshStreams_[streamIndex], dispatcher_, (*meshSignal_)[streamIndex],
            profilerInput_.stage));
    }
    HCCL_DEBUG("AllGatherFakeMeshAicpu finished: rank[%u]", rank);
    return HCCL_SUCCESS;
}
REGISTER_TEMPLATE(TemplateType::TEMPLATE_ALL_GATHER_FAKE_MESH_AICPU, AllGatherFakeMeshAicpu);
} // namespace hccl