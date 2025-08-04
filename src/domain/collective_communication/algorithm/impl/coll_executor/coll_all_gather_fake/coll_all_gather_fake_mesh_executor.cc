/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "coll_all_gather_fake_mesh_executor.h"

namespace hccl {
CollAllGatherFakeMeshExecutor::CollAllGatherFakeMeshExecutor(const HcclDispatcher dispatcher,
    std::unique_ptr<TopoMatcher> &topoMatcher)
    : CollAllGatherFakeExecutor(dispatcher, topoMatcher)
{
    DMAReduceFlag_ = false;
}

HcclResult CollAllGatherFakeMeshExecutor::CalcStreamNum(u32& streamNum)
{
    u32 totalStreamNum = topoAttr_.deviceNumPerAggregation > 1U ? topoAttr_.deviceNumPerAggregation - 1U : 1U;
    streamNum = totalStreamNum - 1U;
    HCCL_INFO("[CollAllGatherFakeMeshExecutor][CalcStreamNum] tag[%s] streamNum[%u]",
        tag_.c_str(), streamNum);
    return HCCL_SUCCESS;
}

HcclResult CollAllGatherFakeMeshExecutor::CalcCommInfo(std::vector<LevelNSubCommTransport>& opTransport)
{
    TransportMemType inputType = TransportMemType::RESERVED;
    TransportMemType outputType = TransportMemType::RESERVED;
    CHK_RET(CalcTransportMemType(inputType, outputType));
    CHK_RET(CalcLevel0CommInfo(inputType, outputType, opTransport));
    CHK_RET(CalcLevel1CommInfo(inputType, outputType, opTransport));
    CHK_RET(CalcLevel2CommInfo(inputType, outputType, opTransport));
    return HCCL_SUCCESS;
}

HcclResult CollAllGatherFakeMeshExecutor::CalcTransportMemType(TransportMemType &inputType, TransportMemType &outputType)
{
    if (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE) {
        inputType = TransportMemType::CCL_INPUT;
        outputType = TransportMemType::CCL_OUTPUT;
    } else {
        inputType = TransportMemType::PARAM_INPUT;
        outputType = TransportMemType::PARAM_OUTPUT;
    }
    HCCL_INFO("[CollAllGatherFakeMeshExecutor][CalcTransportMemType] tag[%s] inputType[%d], outputType[%d]",
        tag_.c_str(), inputType, outputType);
    return HCCL_SUCCESS;
}

HcclResult CollAllGatherFakeMeshExecutor::CalcLevel0CommInfo(TransportMemType inputType, TransportMemType outputType,
    std::vector<LevelNSubCommTransport>& opTransport)
{
    CommParaInfo commParaLevel0(COMM_LEVEL0, CommType::COMM_TAG_MESH);
    commParaLevel0.meshSinglePlane = (topoAttr_.deviceType == DevType::DEV_TYPE_910B) &&
        topoMatcher_->GetExternalInputHcclDeterministic() == DETERMINISTIC_DISABLE &&
        (workflowMode_ != HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel0, opTransport[COMM_LEVEL0], inputType, outputType));
    return HCCL_SUCCESS;
}

HcclResult CollAllGatherFakeMeshExecutor::CalcLevel1CommInfo(TransportMemType inputType, TransportMemType outputType,
    std::vector<LevelNSubCommTransport>& opTransport)
{
    CommParaInfo commParaLevel1(COMM_LEVEL1, CommType::COMM_TAG_RING_INNER);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel1, opTransport[commParaLevel1.commPlane], inputType, outputType));
    HCCL_INFO("[CollAllGatherFakeMeshExecutor][CalcLevel1CommInfo] Calc RingCommInfo Finish");
    return HCCL_SUCCESS;
}

HcclResult CollAllGatherFakeMeshExecutor::CalcLevel2CommInfo(TransportMemType inputType, TransportMemType outputType,
    std::vector<LevelNSubCommTransport>& opTransport)
{
    CommParaInfo commParaLevel2(COMM_LEVEL2, CommType::COMM_TAG_RING_INNER);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel2, opTransport[COMM_LEVEL2], inputType, outputType));
    HCCL_INFO("[CollAllGatherFakeMeshExecutor][CalcLevel2CommInfo] Calc RingCommInfo Finish");
    return HCCL_SUCCESS;
}

u64 CollAllGatherFakeMeshExecutor::CalcLoopMaxCount(const u64 cclBuffSize, const u32 unitSize)
{
    // 中转内存单次最多能够接受的output count
    u64 maxCountPerLoop = cclBuffSize / topoAttr_.userRankSize / HCCL_MIN_SLICE_ALIGN
        * HCCL_MIN_SLICE_ALIGN / unitSize;
    HCCL_DEBUG("[CollAllGatherFakeMeshExecutor][CalcLoopMaxCount] "
        "using default userRank [%u] maxCountPerLoop[%llu]", topoAttr_.userRank, maxCountPerLoop);
    return maxCountPerLoop;
}

HcclResult CollAllGatherFakeMeshExecutor::KernelRun(const OpParam &param, ExecMem &execMem)
{
    HCCL_CONFIG_INFO(HCCL_ALG, "[CollAllGatherFakeMeshExecutor][KernelRun]allgather mesh start");
    u32 perDataSize = SIZE_TABLE[param.DataDes.dataType];

    // 获取子通信域信息
    CHK_RET(CheckCommSize(COMM_LEVEL0, COMM_INDEX_0 + 1));
    SubCommInfo level0CommInfo = GetSubCommInfo(COMM_LEVEL0, COMM_INDEX_0);
    u32 level0RankSize = level0CommInfo.localRankSize;
    u32 commIndex = level0CommInfo.localRank;
    CHK_RET(CheckCommSize(COMM_LEVEL1, commIndex + 1));
    SubCommInfo level1CommInfo = GetSubCommInfo(COMM_LEVEL1, commIndex);
    u32 serverIndex = level1CommInfo.localRank;
    u32 level1RankSize = level1CommInfo.localRankSize;
    SubCommInfo level2CommInfo = GetSubCommInfo(COMM_LEVEL2, COMM_INDEX_0);
    u32 superPodIndex = level2CommInfo.localRank;
    u32 level2RankSize = level2CommInfo.localRankSize;

    u64 inputMemSize = execMem.inputMem.size();
    u64 baseOffset = serverIndex * inputMemSize * level0RankSize + superPodIndex * inputMemSize * level0RankSize * level1RankSize;
    u64 level0Offset = commIndex * inputMemSize;
    DeviceMem dstMem = execMem.outputMem.range(baseOffset + level0Offset, inputMemSize);
    CHK_SMART_PTR_NULL(dstMem);
    //  第一步，将数据从input内存拷贝到output内存的对应位置
    HcclResult ret = HcclD2DMemcpyAsync(dispatcher_, dstMem, execMem.inputMem, const_cast<Stream&>(param.stream));
    CHK_PRT_RET(ret != HCCL_SUCCESS,
        HCCL_ERROR("[CollAllGatherFakeMeshExecutor][KernelRun]all gather 4PmeshHD memcpy Failed, Offset[%llu], Size[%llu].",
        baseOffset + level0Offset, inputMemSize), ret);

    // 第二步，各个AI Server 内 multi stream mesh all gather
    std::vector<Slice> dataSegsSlice;                 // 数据分成ranksize份，每份的起始偏移和大小
    std::vector<std::vector<Slice>> multiStreamSlice; // 每个stream使用的数据基于用户buffer的偏移
    u32 sliceNum = level0RankSize;
    CHK_RET(PrepareAllgatherSlice(sliceNum, inputMemSize, dataSegsSlice));
    CHK_RET(ActiveSlaveStreams(param.stream));
    if (sliceNum > 1) {
        // mesh算法stream数量为server内rank数减1
        CHK_RET(AlgTemplateBase::PrepareSliceMeshStreams(dataSegsSlice, sliceNum - 1, multiStreamSlice));

        //  抽取当前用于多环all gather 的output内存数据
        DeviceMem currentOutputMem = execMem.outputMem.range(baseOffset, inputMemSize * level0RankSize);
        CHK_SMART_PTR_NULL(currentOutputMem);

        std::unique_ptr<AlgTemplateBase> level0TempAlg;
        level0TempAlg = AlgTemplateRegistry::Instance().GetAlgTemplate(TemplateType::TEMPLATE_ALL_GATHER_FAKE_MESH_AICPU,
                                                                       dispatcher_);
        CHK_SMART_PTR_NULL(level0TempAlg);
        HCCL_DEBUG("[CollAllGatherFakeMeshExecutor][KernelRun] using mesh algo inter-server.");
        CHK_RET(level0TempAlg->Prepare(algResResp_->slaveStreams, algResResp_->notifiesMain, algResResp_->notifiesAux,
            topoAttr_.userRank, nullptr, commIndex, level0RankSize));
        CHK_RET(level0TempAlg->Prepare(currentOutputMem, currentOutputMem, execMem.inputMem,
            execMem.count * level0RankSize, param.DataDes.dataType, param.stream, HCCL_REDUCE_RESERVED,
            LEVEL0_BRIDGE_RANK_ID, dataSegsSlice, baseOffset));
        u32 rankSize = level0RankSize;
        CHK_RET(level0TempAlg->RegisterProfiler((rankSize << PROF_RANKSIZE_OFFSET_OF_PLANEID) + commIndex,
            PROF_STAGE_1, HCCL_EXEC_STEP_NOT_SET, param.stream));
        CHK_RET(RunTemplate(level0TempAlg, level0CommInfo));
        HCCL_DEBUG("[CollAllGatherFakeMeshExecutor][KernelRun] all gather mesh outer run success");
    }

    //  第三步， AI server 间 recursive halving doubling all gather
    u64 hdSize = inputMemSize * level0RankSize;
    u64 hdCount = hdSize / perDataSize;

    std::unique_ptr<AlgTemplateBase> level1TempAlg;
    level1TempAlg = AlgTemplateRegistry::Instance().GetAlgTemplate(
        TemplateType::TEMPLATE_ALL_GATHER_FAKE_RING_LEVEL1, dispatcher_);
    HCCL_DEBUG("[CollAllGatherFakeMeshExecutor][KernelRun] using ring algo inter-server.");
    CHK_SMART_PTR_NULL(level1TempAlg);

    baseOffset = superPodIndex * inputMemSize * level0RankSize * level1RankSize;
    DeviceMem currentlevel1OutputMem = execMem.outputMem.range(baseOffset, inputMemSize * level0RankSize * level1RankSize);
    CHK_SMART_PTR_NULL(currentlevel1OutputMem);
    //  此处虽然带入inputMem作为scratch mem, 但inputMem 不能被使用
    CHK_RET(level1TempAlg->Prepare(currentlevel1OutputMem, currentlevel1OutputMem, execMem.inputMem, hdCount,
        param.DataDes.dataType, param.stream, HcclReduceOp::HCCL_REDUCE_RESERVED, INVALID_VALUE_RANKID,
        std::vector<Slice>(COMM_INDEX_0), baseOffset));

    CHK_RET(level1TempAlg->RegisterProfiler((level1RankSize << PROF_RANKSIZE_OFFSET_OF_PLANEID) + serverIndex,
        PROF_STAGE_2, HCCL_EXEC_STEP_NOT_SET, param.stream));
 
    CHK_RET(RunTemplate(level1TempAlg, level1CommInfo));
 
    HCCL_DEBUG("[CollAllGatherFakeMeshExecutor][KernelRun] ring inner run success");

    u64 level2hdSize = inputMemSize * level0RankSize * level1RankSize;
    u64 level2hdCount = level2hdSize / perDataSize;

    std::unique_ptr<AlgTemplateBase> level2TempAlg;
    level2TempAlg = AlgTemplateRegistry::Instance().GetAlgTemplate(
        TemplateType::TEMPLATE_ALL_GATHER_FAKE_RING_LEVEL2, dispatcher_);
    HCCL_DEBUG("[CollAllGatherFakeMeshExecutor][KernelRun] using ring algo superpod-inter-server.");
    CHK_SMART_PTR_NULL(level2TempAlg);
    //  此处虽然带入inputMem作为scratch mem, 但inputMem 不能被使用
    CHK_RET(level2TempAlg->Prepare(execMem.outputMem, execMem.outputMem, execMem.inputMem, level2hdCount,
        param.DataDes.dataType, param.stream, HcclReduceOp::HCCL_REDUCE_RESERVED, INVALID_VALUE_RANKID,
        std::vector<Slice>(COMM_INDEX_0), 0));

    CHK_RET(level2TempAlg->RegisterProfiler((level2RankSize << PROF_RANKSIZE_OFFSET_OF_PLANEID) + superPodIndex,
        PROF_STAGE_0, HCCL_EXEC_STEP_NOT_SET, param.stream));
    CHK_RET(RunTemplate(level2TempAlg, level2CommInfo));
    return HCCL_SUCCESS;
}

REGISTER_EXEC("AllGatherFakeMeshExecutor", AllGatherFakeMesh, CollAllGatherFakeMeshExecutor);
} // namespace hccl
