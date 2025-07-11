/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coll_custom_allgather_mesh_executor.h"

namespace hccl {
CollCustomAllGatherMeshExecutor::CollCustomAllGatherMeshExecutor(
    const HcclDispatcher dispatcher, std::unique_ptr<TopoMatcher> &topoMatcher)
    : CollAllGatherExecutor(dispatcher, topoMatcher)
{
    DMAReduceFlag_ = true;
}

// 计算单个循环处理的最大数据
u64 CollCustomAllGatherMeshExecutor::CalcLoopMaxCount(const u64 cclBuffSize, const u32 unitSize)
{
    u64 maxCountPerLoop = cclBuffSize / unitSize;
    return maxCountPerLoop;
}

HcclResult CollCustomAllGatherMeshExecutor::CalcScratchMemSize(u64& scratchMemSize)
{
    // 不需要额外的scratch
    scratchMemSize = 0U;
    return HCCL_SUCCESS;
}

HcclResult CollCustomAllGatherMeshExecutor::CalcStreamNum(u32& streamNum)
{
    // 只计算从流数量
    u32 totalStreamNum = topoAttr_.deviceNumPerAggregation;
    streamNum = totalStreamNum - 1U;
    return HCCL_SUCCESS;
}

HcclResult CollCustomAllGatherMeshExecutor::CalcNotifyNum(u32 streamNum, u32 &notifyNum)
{
    // notify数量是从流的两倍
    notifyNum = 2U * streamNum;
    return HCCL_SUCCESS;
}

HcclResult CollCustomAllGatherMeshExecutor::CalcCommInfo(std::vector<LevelNSubCommTransport>& opTransport)
{
    // 建立mesh链路
    CommParaInfo commParaLevel0(COMM_LEVEL0, CommType::COMM_TAG_MESH);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel0, opTransport[COMM_LEVEL0],
        TransportMemType::CCL_INPUT, TransportMemType::CCL_OUTPUT));
    return HCCL_SUCCESS;
}

HcclResult CollCustomAllGatherMeshExecutor::KernelRun(const OpParam &param, ExecMem &execMem)
{
    u32 unitSize = SIZE_TABLE[param.DataDes.dataType]; // 计算数据类型的字节数
    u64 curSize = execMem.count * unitSize; // 本次循环需要处理的数据量，按字节计算

    hccl::Stream& masterStream = const_cast<hccl::Stream&>(param.stream); // param.stream为主流
    // 本地搬运数据从userInput到CCL_Output
    DeviceMem src;
    DeviceMem dst;
    src = DeviceMem::create(execMem.inputPtr, curSize);
    dst = DeviceMem::create(execMem.outputMem.ptr(), curSize); // execMem.outputMem表示本端CCL_Output
    CHK_RET(HcclD2DMemcpyAsync(dispatcher_, dst, src, masterStream));

    // 主流通知从流启动任务
    // algResResp_->slaveStreams 是框架根据资源诉求创建的从流
    // 框架创建 从流数量 * 2 个notify，其中一半（algResResp_->notifiesAux）放在从流上（放在从流上表示在从流上执行wait）
    // 这边在主流上编排Post类型的Task
    for (u32 signalIndex = 0; signalIndex < algResResp_->slaveStreams.size(); signalIndex++) {
        CHK_RET(LocalNotify::Post(masterStream, dispatcher_, algResResp_->notifiesAux[signalIndex],
            PROF_STAGE_1));
    }

    // 从流等待主流的通知
    // 在从流上编排Wait类型的Task
    for (u32 streamIndex = 0; streamIndex < algResResp_->slaveStreams.size(); streamIndex++) {
        CHK_RET(LocalNotify::Wait(algResResp_->slaveStreams[streamIndex], dispatcher_,
            algResResp_->notifiesAux[streamIndex], PROF_STAGE_1));
    }

    // 获取第0层第0个子通信域
    CHK_RET(CheckCommSize(COMM_LEVEL0, COMM_INDEX_0 + 1));
    SubCommInfo level0CommInfo = GetSubCommInfo(COMM_LEVEL0, COMM_INDEX_0);

    // 从本地CCL_Output与远端CCL_Output中读取数据到userOutput
    src = dst;
    dst = DeviceMem::create(static_cast<char *>(execMem.outputPtr) + level0CommInfo.localRank * param.DataDes.count * unitSize, curSize);
    // 拷贝本rank数据到userOutput
    CHK_RET(HcclD2DMemcpyAsync(dispatcher_, dst, src, masterStream));

    // 有localRankSize - 1个远端rank，也有localRankSize - 1个从流，一条流和一个远端rank通信
    for (u32 round = 0; round < level0CommInfo.localRankSize - 1; round++) {
        // 计算本迭代通信的从流和远端rank
        Stream& subStream = algResResp_->slaveStreams[round];
        u32 dstRank = (level0CommInfo.localRank + round + 1) % level0CommInfo.localRankSize;
        // 前同步
        CHK_RET(level0CommInfo.links[dstRank]->TxAck(subStream));
        CHK_RET(level0CommInfo.links[dstRank]->RxAck(subStream));

        // 获取远端CCL_Output地址
        void *remMemPtr = nullptr;
        CHK_RET(level0CommInfo.links[dstRank]->GetRemoteMem(UserMemType::OUTPUT_MEM, &remMemPtr));
        src = DeviceMem::create(static_cast<char *>(remMemPtr), curSize);
        // 这边dst的偏移计算可参考PPT中循环切片数据搬运流程
        dst = DeviceMem::create(static_cast<char *>(execMem.outputPtr) + dstRank * param.DataDes.count * unitSize, curSize);
        CHK_RET(HcclD2DMemcpyAsync(dispatcher_, dst, src, subStream,
            level0CommInfo.links[dstRank]->GetRemoteRank(), level0CommInfo.links[dstRank]->GetLinkType()));
        // 后同步
        CHK_RET(level0CommInfo.links[dstRank]->TxDataSignal(subStream));
        CHK_RET(level0CommInfo.links[dstRank]->RxDataSignal(subStream));
    }

    // 从流通知主流任务完成
    // algResResp_->slaveStreams 是框架根据资源诉求创建的从流
    // 框架创建 从流数量 * 2 个notify，其中一半（algResResp_->notifiesMain）放在主流上（放在主流上表示在主流上执行wait）
    // 这边在从流上编排Post类型的Task
    for (u32 streamIndex = 0; streamIndex < algResResp_->slaveStreams.size(); streamIndex++) {
        CHK_RET(LocalNotify::Post(algResResp_->slaveStreams[streamIndex], dispatcher_,
            algResResp_->notifiesMain[streamIndex], PROF_STAGE_1));
    }

    // 主流等待从流的通知
    // 在主流上编排Wait类型的Task
    for (u32 signalIndex = 0; signalIndex < algResResp_->slaveStreams.size(); signalIndex++) {
        CHK_RET(LocalNotify::Wait(masterStream, dispatcher_, algResResp_->notifiesMain[signalIndex],
            PROF_STAGE_1));
    }

    return HCCL_SUCCESS;
}

REGISTER_EXEC("CustomAllGatherMesh", CustomAllGatherMesh, CollCustomAllGatherMeshExecutor);

} // namespace hccl