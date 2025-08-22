/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <sstream>
#include <slog.h>

#include "algorithm/aicpu_hccl_dispatcher.h"
#include "common/sqe_context.h"
#include "common/aicpu_hccl_common.h"
#include "mc2_trace_utils.h"
#include "profiling_manager_device.h"
#include "framework/aicpu_communicator.h"
#include "log.h"
#include "hccl_types.h"
#include "utils/mc2_aicpu_utils.h"
#include "transport_pub.h"

using namespace HcclApi;
namespace {
#define HCCL_LOG_BY_LEVEL(level, format, ...) do {  \
    switch (level) {                                \
        case DLOG_INFO:                             \
            HCCL_INFO(format, ##__VA_ARGS__);       \
            break;                                  \
        case DLOG_ERROR:                            \
            HCCL_ERROR(format, ##__VA_ARGS__);      \
            break;                                  \
        default:                                    \
            HCCL_RUN_INFO(format, ##__VA_ARGS__);   \
            break;                                  \
        }                                           \
    } while (0)
}

struct hcclCommAicpuRecovery {
    std::mutex commAicpuRecoverMutex;
    std::unordered_map<std::string, hccl::HcclCommAicpu *> recoveryCommMap;  // 【NsTest】这里Ns快恢时候的通信域
};
hcclCommAicpuRecovery g_commAicpuRecovery;

int32_t MC2AicpuUtils::GetCpuId()
{
    static thread_local int32_t curCpu = -1;
    if (curCpu < 0) {
        curCpu = sched_getcpu();
    }
    return curCpu;
}

int32_t MC2AicpuUtils::GetCurClusterId()
{
    return !!(GetCpuId() & (AICPU_CNT / CLUSTER_CNT));
}

void MC2AicpuUtils::PrintHcclCombinOpParam(const HccCommResParamTask &commParam)
{
	if (!HcclCheckLogLevel(HCCL_LOG_INFO)) {
        return;
    }
    HCCL_INFO("HccCommResParamTask.workSpace %p", commParam.mc2WorkSpace.workSpace);
    HCCL_INFO("HccCommResParamTask.workSpaceSize %lu", commParam.mc2WorkSpace.workSpaceSize);
    HCCL_INFO("HccCommResParamTask.rankId %u", commParam.rankId);
    HCCL_INFO("HccCommResParamTask.rankNum %u", commParam.rankNum);
    HCCL_INFO("HccCommResParamTask.winSize %lu", commParam.winSize);
    for (uint32_t i = 0; i < AC_MAX_RANK_NUM; i++) {
        HCCL_INFO("HccCommResParamTask.windowsIn[%u] %p, windowsOut[%u] %p",
            i, commParam.windowsIn[i], i, commParam.windowsOut[i]);
    }
    for (uint32_t i = 0; i < AC_MAX_RANK_NUM; i++) {
        const HcclStreamInfo &sinfo = commParam.streamInfo[i];
        HCCL_INFO("HccCommResParamTask.streamInfo[%u] streamId %d, sqId %u, cqId %lu logicCqid %u",
            i,
            sinfo.streamIds,
            sinfo.sqIds,
            sinfo.cqIds,
            sinfo.logicCqids);
    }
    for (uint32_t i = 0; i < AC_MAX_RANK_NUM * 2; i++) { // 2 is number of noIpcNotify
        const HcclSignalInfo &sinfo = commParam.signalInfo.noIpcNotifys[i];
        HCCL_INFO("HccCommResParamTask.noIpcNotifys[%u] resId %lu, addr %p, devId %u, tsId %u, rankId %u", i,
            sinfo.resId, sinfo.addr, sinfo.devId, sinfo.tsId, sinfo.rankId);
    }
    for (uint32_t i = 0; i < AC_MAX_RANK_NUM * 4; i++) { // 4 is number of ipcNotifys
        const HcclSignalInfo &sinfo = commParam.signalInfo.ipcNotifys[i];
        HCCL_INFO("HccCommResParamTask.ipcNotifys[%u] resId %lu, addr %p, devId %u, tsId %u, rankId %u", i,
            sinfo.resId, sinfo.addr, sinfo.devId, sinfo.tsId, sinfo.rankId);
    }
    for (uint32_t i = 0; i < AC_MAX_RANK_NUM; i++) {
        const HcclSignalInfo &sinfo = commParam.signalInfo.noIpcEvents[i];
        HCCL_INFO("HccCommResParamTask.noIpcEvents[%u] resId %lu, addr %p, devId %u, tsId %u, rankId %u", i,
            sinfo.resId, sinfo.addr, sinfo.devId, sinfo.tsId, sinfo.rankId);
    }

    for (uint32_t i = 0; i < AICPU_OP_NOTIFY_NUM; i++) {
        const HcclSignalInfo &sinfo = commParam.signalInfo.aicpuOpNotify[i];
        HCCL_INFO("HccCommResParamTask.aicpuOpNotify[%u] resId %lu, addr %p, devId %u, tsId %u, rankId %u", i,
            sinfo.resId, sinfo.addr, sinfo.devId, sinfo.tsId, sinfo.rankId);
    }
    const auto &sigInfo = commParam.signalInfo.aicpuNotify;
    HCCL_INFO("HccCommResParamTask.aicpuNotify resId %lu, addr %p, devId %u, tsId %u, rankId %u", sigInfo.resId,
        sigInfo.addr, sigInfo.devId, sigInfo.tsId, sigInfo.rankId);
    HCCL_INFO("HccCommResParamTask.determinism %u", commParam.config.deterministic);
    HCCL_INFO("HccCommResParamTask.overflowAddr %llx", commParam.overFlowAddr);
    HCCL_INFO("HccCommResParamTask.retryParams: retryEnable %u", commParam.config.retryEnable);
}

void MC2AicpuUtils::PrintHcclOpResParam(const HcclOpResParam *resParam)
{
    HCCL_INFO("HcclOpResParam.rankId %u", resParam->localUsrRankId);
    HCCL_INFO("HcclOpResParam.rankNum %u", resParam->rankSize);

    HCCL_INFO("HcclOpResParam.windowSize %lu", resParam->winSize);
    HCCL_INFO("HcclOpResParam.workSpaceAddr %p", resParam->mc2WorkSpace.workSpace);
    HCCL_INFO("HcclOpResParam.workSpaceSize %lu", resParam->mc2WorkSpace.workSpaceSize);
    for (uint32_t i = 0; i < resParam->localRes.streamNum; i++) {
        const auto streamInfo = resParam->localRes.streamParam[i].streamInfo;
        HCCL_INFO("HcclOpResParam.streamInfo[%u] streamId %d sqId %u cqId %u logicCqid %u", i, streamInfo.streamIds,
                  streamInfo.sqIds, streamInfo.cqIds, streamInfo.logicCqids);
    }
    const auto mainStreamInfo = resParam->localRes.mainStreamParam.streamInfo;
    HCCL_INFO("HcclOpResParam.mainStreamInfo streamId %d sqId %u cqId %u logicCqid %u", mainStreamInfo.streamIds,
              mainStreamInfo.sqIds, mainStreamInfo.cqIds, mainStreamInfo.logicCqids);
    for (uint32_t i = 0; i < resParam->localRes.signalNum; i++) {
        const auto &signals = resParam->localRes.localSignals[i];
        HCCL_INFO("HcclOpResParam.localSignals[%u] resId %llx addr %llx devId %u tsId %u rankId %u", i, signals.resId,
                  signals.addr, signals.devId, signals.tsId, signals.rankId);
    }

    for (uint32_t i = 0; i < AICPU_OP_NOTIFY_MAX_NUM; i++) {
        const auto &aicpuOpNotify = resParam->localRes.aicpuOpNotify[i];
        HCCL_INFO("HcclOpResParam.aicpuOpNotify[%u] resId %llx addr %llx devId %u tsId %u rankId %u", i, aicpuOpNotify.resId,
                  aicpuOpNotify.addr, aicpuOpNotify.devId, aicpuOpNotify.tsId, aicpuOpNotify.rankId);
    }
    HCCL_INFO("HcclOpResParam.determinism %u", resParam->config.deterministic);
}

void MC2AicpuUtils::PrintHcclCommParamDesc(const HcclCommParamDesc &desc)
{
    auto ctx = AicpuGetComContext();
    if (ctx == nullptr || ctx->logLevel > HCCL_LOG_INFO) {
        return;
    }
    HCCL_INFO("HcclCommParamDesc.version %lu", desc.version);
    HCCL_INFO("HcclCommParamDesc.groupNum %lu", desc.groupNum);
    HCCL_INFO("HcclCommParamDesc.hasFfts %lu", desc.hasFfts);
    HCCL_INFO("HcclCommParamDesc.tilingOff %lu", desc.tilingOff);
    HCCL_INFO("HcclCommParamDesc.isDyn %lu", desc.isDyn);
}

void MC2AicpuUtils::PrintKFCTask(const KFCTask &task)
{
    auto ctx = AicpuGetComContext();
    if (ctx == nullptr || ctx->logLevel > HCCL_LOG_INFO) {
        return;
    }
    HCCL_INFO("KFCTask.inputA Addr %lu", task.inputA);
    HCCL_INFO("KFCTask.outputC Addr %lu", task.outputC);
    HCCL_INFO("KFCTask.commOut Addr %lu", task.commOut);
    HCCL_INFO("KFCTask.context Addr %lu", task.context);
    HCCL_INFO("KFCTask.workSpace Addr %lu", task.workSpace);
}

void MC2AicpuUtils::PrintTilingData(const HcclKFCTilingData &tilingData, bool errorFlag)
{
    const s32 logLevel = (errorFlag ? DLOG_ERROR : DLOG_INFO);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.sendOff %lu.", tilingData.sendOff);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.recvOff %lu.", tilingData.recvOff);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.tailSendOff %lu.", tilingData.tailSendOff);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.tailRecvOff %lu.", tilingData.tailRecvOff);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.sendCnt %lu.", tilingData.sendCnt);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.recvCnt %lu.", tilingData.recvCnt);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.tailSendCnt %lu.", tilingData.tailSendCnt);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.tailRecvCnt %lu.", tilingData.tailRecvCnt);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.totalCnt %lu.", tilingData.totalCnt);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.turnNum %u.", tilingData.turnNum);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.tailNum %u.", tilingData.tailNum);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.stride %u.", tilingData.stride);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.workspaceOff %u.", tilingData.workspaceOff);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.notifyOff %u.", tilingData.notifyOff);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.notifyBeginCnt %u.", tilingData.notifyBeginCnt);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.notifyEndCnt %u.", tilingData.notifyEndCnt);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.useBufferType %u.", tilingData.useBufferType);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.funID %u.", tilingData.funID);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.dataType %u.", tilingData.dataType);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.groupNum %u.", tilingData.groupNum);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.reuseMode %u.", tilingData.reuseMode);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.commType %u.", tilingData.commType);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.reduceOp %u.", tilingData.reduceOp);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.commOrder %u.", tilingData.commOrder);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.waitPolicy %u.", tilingData.waitPolicy);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.rspPolicy %u.", tilingData.rspPolicy);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.exitPolicy %u.", tilingData.exitPolicy);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.commAlg %u.", tilingData.commAlg);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.taskType %u.", tilingData.taskType);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.debugMode %u.", tilingData.debugMode);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.stepSize %u.", tilingData.stepSize);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.sendArgIndex %u.", tilingData.sendArgIndex);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.recvArgIndex %u.", tilingData.recvArgIndex);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.commOutArgIndex %u.", tilingData.commOutArgIndex);
    HCCL_LOG_BY_LEVEL(logLevel, "HcclKFCTilingData.hasCommOut %u.", tilingData.hasCommOut);
}

void MC2AicpuUtils::PrintTilingData(const Mc2InitTilingInner &tilingData, bool errorFlag)
{
    const s32 logLevel = (errorFlag ? DLOG_ERROR : DLOG_INFO);
    HCCL_LOG_BY_LEVEL(logLevel, "version %lu.", static_cast<u64>(tilingData.version));
    HCCL_LOG_BY_LEVEL(logLevel, "mc2HcommCnt %lu.", static_cast<u64>(tilingData.mc2HcommCnt));
    HCCL_LOG_BY_LEVEL(logLevel, "debugMode %lu.", static_cast<u64>(tilingData.debugMode));
    HCCL_LOG_BY_LEVEL(logLevel, "preparePosition %lu.", static_cast<u64>(tilingData.preparePosition));
    HCCL_LOG_BY_LEVEL(logLevel, "queueNum %lu.", static_cast<u64>(tilingData.queueNum));
    HCCL_LOG_BY_LEVEL(logLevel, "commBlockNum %lu.", static_cast<u64>(tilingData.commBlockNum));
}

void MC2AicpuUtils::PrintTilingData(const std::string &desc, const Mc2CcTilingInner &tilingData, bool runFlag)
{
    const s32 logLevel = (runFlag ? DLOG_EVENT : DLOG_INFO);
    HCCL_LOG_BY_LEVEL(logLevel, "%s: Mc2CcTilingInner[skipLocalRankCopy %u, skipBufferWindowCopy %u, stepSize %u, "
                                "version %u, groupName %s, algConfig %s, opType %d, reduceType %d]",
                                desc.c_str(), tilingData.skipLocalRankCopy, tilingData.skipBufferWindowCopy,
                                tilingData.stepSize, tilingData.version, std::string(tilingData.groupName).c_str(),
                                std::string(tilingData.algConfig).c_str(), tilingData.opType, tilingData.reduceType);
}

void MC2AicpuUtils::PrintMsg(const std::string &desc, const HcclMsg &msg, bool runFlag)
{
    const s32 logLevel = (runFlag ? DLOG_EVENT : DLOG_INFO);
    const HcclTilingVersion ver = msg.addMsg.v0Msg.version;
    if (ver != HcclTilingVersion::DEPRECATED_TILING_VERSION) {
        HCCL_LOG_BY_LEVEL(logLevel, "%s: Msg[version %u, commType %u, opType %u, sendBuffer %p, recvBuffer %p, "
                                    "dataCnt %lu, strideCount %lu, ccOpTilingData %#llx, valid %u, hcclDataType %u, "
                                    "repeatCnt %u, selfHandleID %d, seqNum %u, xorCheck %u]", desc.c_str(),
                                    static_cast<u32>(msg.addMsg.v0Msg.version), static_cast<u32>(msg.commType.msgType),
                                    static_cast<u32>(msg.opType), msg.sendBuffer, msg.recvBuffer, msg.dataCnt,
                                    msg.strideCount, msg.addMsg.v1Msg.ccOpTilingData, msg.addMsg.v1Msg.valid,
                                    static_cast<u32>(msg.addMsg.v1Msg.hcclDataType), msg.addMsg.v1Msg.repeatCnt,
                                    static_cast<s32>(msg.addMsg.v1Msg.selfHandleID), msg.addMsg.v1Msg.seqNum,
                                    msg.addMsg.v1Msg.xorCheck);
        if (ver == HcclTilingVersion::NEW_TILING_VERSION && msg.addMsg.v1Msg.ccOpTilingData != 0UL) {
            PrintTilingData(desc, *(reinterpret_cast<Mc2CcTilingInner *>(msg.addMsg.v1Msg.ccOpTilingData)), runFlag);
        }
    } else {
        HCCL_LOG_BY_LEVEL(logLevel, "%s: Msg[version %u, commType %u, opType %u, sendBuffer %p, recvBuffer %p, "
                                    "dataCnt %lu, strideCount %lu, hcclDataType %u, p2pSrcDestRankId %u, valid %u, "
                                    "repeatCnt %u, everyTurnRsp %u, everyTurnWait %u, commDepGroupID %d, "
                                    "commDepHandleID %d, selfHandleID %d, seqNum %u, xorCheck %u]",
                                    desc.c_str(), static_cast<u32>(msg.addMsg.v0Msg.version),
                                    static_cast<u32>(msg.commType.msgType), static_cast<u32>(msg.opType),
                                    msg.sendBuffer, msg.recvBuffer, msg.dataCnt, msg.strideCount,
                                    static_cast<u32>(msg.addMsg.v0Msg.hcclDataType), msg.addMsg.v0Msg.p2pSrcDestRankId,
                                    msg.addMsg.v0Msg.valid, msg.addMsg.v0Msg.repeatCnt, msg.addMsg.v0Msg.everyTurnRsp,
                                    msg.addMsg.v0Msg.everyTurnWait, msg.addMsg.v0Msg.commDepGroupID,
                                    msg.addMsg.v0Msg.commDepHandleID, msg.addMsg.v0Msg.selfHandleID,
                                    msg.addMsg.v0Msg.seqNum, msg.addMsg.v0Msg.xorCheck);
    }
}

std::string MC2AicpuUtils::GetMsgSimpleStr(const HcclMsg &msg)
{
    const HcclTilingVersion ver = msg.addMsg.v0Msg.version;
    std::stringstream ss;
    ss << std::to_string(static_cast<u32>(msg.commType.msgType)) << ",";
    ss << std::to_string(static_cast<u32>(msg.opType)) << ",";
    ss << "0x" << std::hex << msg.sendBuffer << ",";
    ss << "0x" << std::hex << msg.recvBuffer << ",";
    ss << std::to_string(msg.dataCnt) << ",";
    ss << std::to_string(msg.strideCount) << ",";
    if (ver != HcclTilingVersion::DEPRECATED_TILING_VERSION) {
        ss << "0x" << std::hex << msg.addMsg.v1Msg.ccOpTilingData << ",";
        ss << "0x" << std::hex << msg.addMsg.v1Msg.valid << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v1Msg.hcclDataType)) << ",";
        ss << std::to_string(msg.addMsg.v1Msg.repeatCnt) << ",";
        ss << std::to_string(static_cast<s32>(msg.addMsg.v1Msg.selfHandleID)) << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v1Msg.seqNum)) << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v1Msg.version)) << ",";
        ss << std::to_string(msg.addMsg.v1Msg.xorCheck) << ".";
    } else {
        ss << std::to_string(static_cast<u32>(msg.addMsg.v0Msg.hcclDataType)) << ",";
        ss << std::to_string(msg.addMsg.v0Msg.p2pSrcDestRankId) << ",";
        ss << "0x" << std::hex << msg.addMsg.v0Msg.valid << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v0Msg.repeatCnt)) << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v0Msg.everyTurnRsp)) << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v0Msg.everyTurnWait)) << ",";
        ss << std::to_string(static_cast<s32>(msg.addMsg.v0Msg.commDepGroupID)) << ",";
        ss << std::to_string(static_cast<s32>(msg.addMsg.v0Msg.commDepHandleID)) << ",";
        ss << std::to_string(static_cast<s32>(msg.addMsg.v0Msg.selfHandleID)) << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v0Msg.seqNum)) << ",";
        ss << std::to_string(static_cast<u32>(msg.addMsg.v0Msg.version)) << ",";
        ss << std::to_string(msg.addMsg.v0Msg.xorCheck) << ",";
    }
    return ss.str();
}

std::string MC2AicpuUtils::GetMsgSimpleStr(u32 rankSize, const HcclMsgExt &msg)
{
    std::stringstream ss;
    ss << "sendCounts:";
    for (u32 i = 0; i < rankSize; ++i) {
        ss << msg.sendCounts[i] << ",";
    }
    ss << " sendOffset:";
    for (u32 i = 0; i < rankSize; ++i) {
        ss << msg.sendOffset[i] << ",";
    }
    ss << " recvCounts:";
    for (u32 i = 0; i < rankSize; ++i) {
        ss << msg.recvCounts[i] << ",";
    }
    ss << " recvOffset:";
    for (u32 i = 0; i < rankSize; ++i) {
        ss << msg.recvOffset[i] << ",";
    }
    return ss.str();
}

void MC2AicpuUtils::PrintMC2AicpuContext(const AicpuComContext &ctx, bool errorFlag)
{
    const s32 logLevel = (errorFlag ? DLOG_ERROR : DLOG_INFO);
    HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.devId %u", ctx.devId);
    HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.ssid %u", ctx.ssid);
    HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.rankId %u", ctx.rankId);
    HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.rankNum %u", ctx.rankNum);
    HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.windowSize %lu", ctx.windowSize);
    HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.workSpaceAddr %p", ctx.workSpaceAddr);
    for (uint32_t i = 0; i < AC_MAX_RANK_NUM; i++) {
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.eventIds[%u] %lu", i, ctx.eventIds[i]);

        const auto &si = ctx.streamInfo[i];
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.streamInfo[%u] streamId %d sqId %d depth %u addr %p",
                          i, si.actualStreamId, si.sqId, si.sqDepth, si.sqBaseAddr);

        const auto &noIpcPre = ctx.noIpcPreNotify[i];
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.noIpcPreNotify[%u] addr %p notifyId %d",
                          i, noIpcPre.address, noIpcPre.actualNotifyId);

        const auto &noIpcPost = ctx.noIpcPostNotify[i];
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.noIpcPostNotify[%u] addr %p notifyId %d",
                          i, noIpcPost.address, noIpcPost.actualNotifyId);

        const auto &ipcPreRec = ctx.ipcPreRecordNotify[i];
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.ipcPreRecordNotify[%u] addr %p notifyId %d",
                          i, ipcPreRec.address, ipcPreRec.actualNotifyId);

        const auto &ipcPreWait = ctx.ipcPreWaitNotify[i];
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.ipcPreWaitNotify[%u] addr %p notifyId %d",
                          i, ipcPreWait.address, ipcPreWait.actualNotifyId);

        const auto &ipcPostRec = ctx.ipcPostRecordNotify[i];
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.ipcPostRecordNotify[%u] addr %p notifyId %d",
                          i, ipcPostRec.address, ipcPostRec.actualNotifyId);

        const auto &ipcPostWait = ctx.ipcPostWaitNotify[i];
        HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.ipcPostWaitNotify[%u] addr %p notifyId %d",
                          i, ipcPostWait.address, ipcPostWait.actualNotifyId);
    }
    HCCL_LOG_BY_LEVEL(logLevel, "AicpuComContext.determinism %u", ctx.determinism);
}

HcclResult MC2AicpuUtils::TraceProfSubmit()
{
    auto ctx = AicpuGetComContext();
    CHK_PTR_NULL(ctx);
    if (dfx::ProfilingManager::GetProfL1State()) {
        CHK_PRT_RET(dfx::ProfilingManager::ReportTaskInfo() != HCCL_SUCCESS, HCCL_ERROR("prof task info failed"),
            HCCL_E_INTERNAL);
    }
    return HCCL_SUCCESS;
}

HcclResult MC2AicpuUtils::Getkey(const AicpuComContext &ctx, u32 remoteRankId, const void *userAddr,
    u64 length, u32 &outKey, int32_t keyType)
{
    HCCL_INFO("[MC2AicpuUtils][Getkey] addr[%p] len[%llu]", userAddr, length);
    u64 inAddr = reinterpret_cast<u64>(userAddr);
    MemDetails inputMem = (keyType == LOCAL) ? ctx.ibversData[remoteRankId].localInputMem : ctx.ibversData[remoteRankId].remoteInputMem;
    MemDetails outputMem = (keyType == LOCAL) ? ctx.ibversData[remoteRankId].localOutputMem : ctx.ibversData[remoteRankId].remoteOutputMem;

    u64 inputStartAddr  = inputMem.addr;
    u64 inputCCLSize  = inputMem.size;
    u32 inputKey  = inputMem.key;

    u64 outputStartAddr = outputMem.addr;
    u64 outputCCLSize = outputMem.size;
    u32 outputKey = outputMem.key;
    if (inAddr >= inputStartAddr && inAddr < inputStartAddr + inputCCLSize) {
        outKey = inputKey;
    } else if (inAddr >= outputStartAddr && inAddr <= outputStartAddr + outputCCLSize) {
        outKey = outputKey;
    } else {
        HCCL_ERROR("[MC2AicpuUtils][Getkey]src_ptr=%p is out of range, inputmem src[%p], size[%llu];"
                " outputmem src[%p] size[%llu]",
                userAddr, inputStartAddr, inputCCLSize, outputStartAddr, outputCCLSize);
        return HCCL_E_INTERNAL;
    }
    HCCL_INFO("[MC2AicpuUtils][Getkey] addr[%p] length[%llu] outKey[%u], keyType:[%s]",
        userAddr, length, outKey, (keyType == LOCAL) ? "local" : "remote");

    return HCCL_SUCCESS;
}

std::mutex g_mtxForDoorbell;
HcclResult MC2AicpuUtils::PostSend(const AicpuComContext &ctx, u32 remoteRankId, struct std::vector<hccl::Transport::Buffer> &remoteBuf,
    struct std::vector<hccl::Transport::Buffer> &localBuf, bool isWrite)
{
    if (UNLIKELY(remoteRankId >= ctx.rankNum)) {
        HCCL_ERROR("[AicpuIbverbs][PostSend] remoteRankId %u is out of range, ranknum %u",remoteRankId, ctx.rankNum);
        return HCCL_E_PARA;
    }
    CHK_PRT_RET(remoteBuf.size() != localBuf.size(),
        HCCL_ERROR("[AicpuIbverbs][PostSend] remoteBuf list size %u is not equal localBuffer list size %u ",
        remoteBuf.size(), localBuf.size()), HCCL_E_PARA);

    uint32_t len = remoteBuf.size();
    const uint32_t MAX_MEM_NUM = 8;
    CHK_PRT_RET(len > MAX_MEM_NUM,
        HCCL_ERROR("[AicpuIbverbs][PostSend] buffer size is:%u over MAX_MEM_NUM: %u", len, MAX_MEM_NUM), HCCL_E_PARA);

    MemDetails localMems[MAX_MEM_NUM];
    MemDetails remoteMems[MAX_MEM_NUM];
    u32 lkey = 0;
    u32 rkey = 0;
    for (uint32_t index = 0; index < len; index++) {
        u64 remBuffSize = remoteBuf[index].size;
        u64 locBuffSize = localBuf[index].size;
        CHK_PRT_RET(remBuffSize != locBuffSize,
            HCCL_ERROR("[AicpuIbverbs][PostSend] remoteBuf size %u is not equal localBuffer size %u ",
            remBuffSize, locBuffSize), HCCL_E_PARA);
        // 获取WR的lkey和rkey
        CHK_RET(Getkey(ctx, remoteRankId, localBuf[index].addr, locBuffSize, lkey, LOCAL));
        CHK_RET(Getkey(ctx, remoteRankId, remoteBuf[index].addr, remBuffSize, rkey, REMOTE));
        // 设置MemDetails
        localMems[index].addr = reinterpret_cast<u64>(localBuf[index].addr);
        localMems[index].size = locBuffSize;
        localMems[index].key = lkey;

        remoteMems[index].addr = reinterpret_cast<u64>(remoteBuf[index].addr);
        remoteMems[index].size = remBuffSize;
        remoteMems[index].key = rkey;
    }

    u64 db_info = 0;
    u32 memNum = (ctx.ibversData[remoteRankId].qpMode != QPMode::NORMAL) ? 1 : len;
    CHK_RET(LIKELY(isWrite) ?
        hccl::Transport::HcclBatchWrite(ctx.ibversData[remoteRankId], &localMems[0], &remoteMems[0], memNum, db_info) :
        hccl::Transport::HcclBatchRead(ctx.ibversData[remoteRankId], &localMems[0], &remoteMems[0], memNum, db_info));

    if (UNLIKELY(ctx.ibversData[remoteRankId].qpMode != QPMode::NORMAL)) {
        for (u32 i = 1; i < len; i++) {
            CHK_RET(LIKELY(isWrite) ?
                hccl::Transport::HcclBatchWrite(ctx.ibversData[remoteRankId], &localMems[i],
                    &remoteMems[i], 1, db_info) :
                hccl::Transport::HcclBatchRead(ctx.ibversData[remoteRankId], &localMems[i],
                    &remoteMems[i], 1, db_info));
        }
        u64 roceBaseAddr = 0x2000000000ULL;
        u64 roceVfDbCfg0Reg = 0x230ULL;
        u64 chipAddrOffset = 0x80000000000ULL;
        u64 dieAddrOffset = 0x10000000000ULL;
        u64 dbDieIdMask = 0x00ff0000;
        u64 dbDieIdShift = 16; // 16 is dbDieIdShift
        u64 dbAddr = roceBaseAddr + roceVfDbCfg0Reg + chipAddrOffset * ctx.chipId +
            dieAddrOffset * ((ctx.ibversData[remoteRankId].qpInfo.dbIndex & dbDieIdMask) >> dbDieIdShift);
        HCCL_DEBUG("chipId : %llu", ctx.chipId);
        std::lock_guard<std::mutex> lock(g_mtxForDoorbell);
        CHK_RET(DispatcherAicpu::RdmaSend(0, db_info, dbAddr, remoteRankId));
        CHK_RET(DispatcherAicpu::LaunchTask(0));
    }
    return HCCL_SUCCESS;
}

void MC2AicpuUtils::PrintApiBuffer(const void * const buffer, uint64_t totalSize, const std::string &desc)
{
    if (buffer == nullptr) {
        return;
    }
    HCCL_RUN_INFO("%s, buffer: %p totalSize: %lu", desc.c_str(), buffer, totalSize);
    constexpr uint32_t maxPrintNum = 192U;
    constexpr uint32_t partNum = 64U;
    constexpr uint32_t everyNum = 8U;
    uint32_t cnt = totalSize / sizeof(uint32_t);
    const uint32_t * const cmd = reinterpret_cast<const uint32_t *>(buffer);
    if (cnt <= maxPrintNum) {
        if (cnt < everyNum) {
            for (size_t i = 0UL; i < cnt; i++) {
                HCCL_RUN_INFO("%zu: %08x", i, cmd[i]);
            }
        } else {
            // cnt向下取整到最近的8的倍数
            cnt = cnt / everyNum * everyNum;
            for (size_t i = 0UL; i < cnt; i += everyNum) {
                HCCL_RUN_INFO("%zu: %08x %08x %08x %08x %08x %08x %08x %08x", i,
                    cmd[i], cmd[i + 1U], cmd[i + 2U], cmd[i + 3U], cmd[i + 4U], cmd[i + 5U], cmd[i + 6U], cmd[i + 7U]);
            }
        }
    } else {
        // 打印前64个uint32_t数据
        for (size_t i = 0UL; i < partNum; i += everyNum) {
            HCCL_RUN_INFO("%zu: %08x %08x %08x %08x %08x %08x %08x %08x", i,
                cmd[i], cmd[i + 1U], cmd[i + 2U], cmd[i + 3U], cmd[i + 4U], cmd[i + 5U], cmd[i + 6U], cmd[i + 7U]);
        }
        // 打印中间64个uint32_t数据
        size_t start = (cnt / 2) - (partNum / 2);
        for (size_t i = start; i < start + partNum; i += everyNum) {
            HCCL_RUN_INFO("%zu: %08x %08x %08x %08x %08x %08x %08x %08x", i,
                cmd[i], cmd[i + 1U], cmd[i + 2U], cmd[i + 3U], cmd[i + 4U], cmd[i + 5U], cmd[i + 6U], cmd[i + 7U]);
        }
        // 打印后64个uint32_t数据
        for (size_t i = cnt - partNum; i < cnt; i += everyNum) {
            HCCL_RUN_INFO("%zu: %08x %08x %08x %08x %08x %08x %08x %08x", i,
                cmd[i], cmd[i + 1U], cmd[i + 2U], cmd[i + 3U], cmd[i + 4U], cmd[i + 5U], cmd[i + 6U], cmd[i + 7U]);
        }
    }
}


void MC2AicpuUtils::PrintApiBufferByMsgPos(const HcclMsg &msg, uint32_t msgPos)
{
    u64 dataSize;
    if (msg.addMsg.v0Msg.version != HcclTilingVersion::DEPRECATED_TILING_VERSION) {
        dataSize = msg.dataCnt * DataUnitSize(static_cast<HcclDataType>(msg.addMsg.v1Msg.hcclDataType));
    } else {
        dataSize = msg.dataCnt * DataUnitSize(static_cast<HcclDataType>(msg.addMsg.v0Msg.hcclDataType));
    }
    MC2AicpuUtils::PrintApiBuffer(reinterpret_cast<const void *>(msg.sendBuffer), dataSize,
                                  "sendBuffer after comm " + std::to_string(msgPos));
    MC2AicpuUtils::PrintApiBuffer(reinterpret_cast<const void *>(msg.recvBuffer), dataSize,
                                  "recvBuffer after comm " + std::to_string(msgPos));
}

void MC2AicpuUtils::PrintBuffer(const void * const buffer, uint32_t totalSize, const std::string &desc)
{
    if (buffer == nullptr) {
        HCCL_DEBUG("buffer is nullptr");
        return;
    }
#ifndef RUN_TEST
    constexpr uint32_t maxPrintNum = 128U;

    uint32_t cnt = totalSize / sizeof(uint32_t);
    cnt = std::min(cnt, maxPrintNum);
    const uint32_t * const cmd = reinterpret_cast<const uint32_t *>(buffer);

    for (size_t i = 0UL; i < cnt; i += 8U) {
        HCCL_DEBUG("%p %zu %s: %08x %08x %08x %08x %08x %08x %08x %08x", buffer, i, desc.c_str(), cmd[i],
            cmd[i + 1U], cmd[i + 2U], cmd[i + 3U], cmd[i + 4U], cmd[i + 5U], cmd[i + 6U], cmd[i + 7U]);
    }

    if (cnt > maxPrintNum) {
        for (size_t i = cnt - maxPrintNum; i < cnt - 8U; i += 8U) { // 8 is byte size
            HCCL_DEBUG("%p %zu %s: %08x %08x %08x %08x %08x %08x %08x %08x", buffer, i, desc.c_str(), cmd[i],
                cmd[i + 1U], cmd[i + 2U], cmd[i + 3U], cmd[i + 4U], cmd[i + 5U], cmd[i + 6U], cmd[i + 7U]);
        }
    }
#endif
}

uint32_t MC2AicpuUtils::GenXor(HcclMsg *msg) {
    if (msg == nullptr) {
        return UINT32_MAX;
    }
    DataBlock* block = reinterpret_cast<DataBlock*>(msg);
    uint32_t xorVal = 0;
    for (uint32_t i = 0; i < sizeof(DataBlock) / sizeof(u32) - 1U; i++) {
        xorVal ^= block->data[i];
    }
    return xorVal;
}

void MC2AicpuUtils::PrintBuffer(AicpuComContext *ctx, const AivAicpuOpParam &msgAddr)
{
    if (ctx == nullptr || ctx->logLevel > HCCL_LOG_DEBUG) {
        return;
    }
#ifdef __aarch64__
    __asm__ __volatile__("dsb ld" : : : "memory");
#endif
#ifdef __amd64__
    __asm__ __volatile__("" : : : "memory");
#endif

    PrintBuffer(reinterpret_cast<void *>(msgAddr.sendBuffer), msgAddr.count * ctx->unitSize, "after copy, send buffer");
    PrintBuffer(reinterpret_cast<void *>(ctx->rankInfo[ctx->rankId].window), msgAddr.count * ctx->unitSize,
        "after copy, window");
    PrintBuffer(reinterpret_cast<void *>(msgAddr.recvBuffer), msgAddr.count * ctx->unitSize, "after copy, recv buffer");
}

int MC2AicpuUtils::GetSendCnt(AicpuComContext *ctx)
{
    if (ctx == nullptr) {
        return 0;
    }
    return static_cast<int>((reinterpret_cast<AivAicpuOpParam *>(ctx->workSpaceAddr + ctx->notifyOff))->sendCnt);
}

int MC2AicpuUtils::GetRecvCnt(AicpuComContext *ctx)
{
    if (ctx == nullptr) {
        return 0;
    }
    return static_cast<int>((reinterpret_cast<AivAicpuOpParam *>(ctx->workSpaceAddr + ctx->notifyOff +
        ctx->notifyBeginCnt * sizeof(uint8_t) * AC_SQE_SIZE))->rcvCnt);
}

bool MC2AicpuUtils::IsDebugModeEquals(const AicpuComContext &ctx, const uint8_t Mode)
{
    return ctx.debugMode == Mode;
}

bool MC2AicpuUtils::NeedRecordTimeTaken(const AicpuComContext &ctx)
{
    return IsDebugModeEquals(ctx, MC2_DEBUG_TIME_TAKEN) || dfx::ProfilingManager::GetProfL1State();
}

void MC2AicpuUtils::PrintAllHcclMsgArea(HcclMsgArea *hcclMsgArea, u32 rankSize, bool errorFlag)
{
    const s32 logLevel = (errorFlag ? DLOG_ERROR : DLOG_EVENT);
    HCCL_LOG_BY_LEVEL(logLevel, "********* msgArea %p start print **********", hcclMsgArea);
    if (hcclMsgArea == nullptr) {
        return;
    }
    const SingleQueueMsg &msg = hcclMsgArea->commMsg.singleMsg;
    for (uint32_t i = 0; i < HCCL_MSG_CNT; ++i) {
        HcclCMDType type = static_cast<HcclCMDType>(msg.sendMsgs[i].commType.msgType);
        if (type == HcclCMDType::HCCL_CMD_INVALID || type >= HcclCMDType::HCCL_CMD_MAX) {
            continue;
        }
        HCCL_LOG_BY_LEVEL(logLevel, "SendMsg[%d]: %s", i, GetMsgSimpleStr(msg.sendMsgs[i]).c_str());
    }
    // recvMsgList暂不支持，不处理了
    for (uint32_t i = 0; i < HCCL_MSG_CNT; ++i) {
        if (static_cast<HcclCMDType>(msg.sendMsgs[i].commType.msgType) != HcclCMDType::HCCL_CMD_ALLTOALLV) {
            continue;
        }
        HCCL_LOG_BY_LEVEL(logLevel, "MsgExt[%d]: %s", i, GetMsgSimpleStr(rankSize, msg.paramExtMsgList[i]).c_str());
    }

    std::stringstream ssCommitCnt;
    for (uint32_t i = 0; i < HCCL_MSG_CNT; ++i) {
        ssCommitCnt << msg.commitTurnCnt[i].cnt << ",";
    }
    HCCL_LOG_BY_LEVEL(logLevel, "commitTurnCnt: %s", ssCommitCnt.str().c_str());
    std::stringstream ssFinishCnt;
    for (uint32_t i = 0; i < HCCL_MSG_CNT; ++i) {
        ssFinishCnt << msg.finishedTurnCnt[i].cnt << ",";
    }
    HCCL_LOG_BY_LEVEL(logLevel, "finishedTurnCnt: %s", ssFinishCnt.str().c_str());
    HCCL_LOG_BY_LEVEL(logLevel, "********* msgArea %p end print **********", hcclMsgArea);
}

void MC2AicpuUtils::PrintAllHcclMsgAreaForMulti(HcclMsgArea *hcclMsgArea, u32 rankSize, bool errorFlag)
{
    const s32 logLevel = (errorFlag ? DLOG_ERROR : DLOG_EVENT);
    HCCL_LOG_BY_LEVEL(logLevel, "********* msgArea %p start print **********", hcclMsgArea);
    if (hcclMsgArea == nullptr) {
        return;
    }
    const MultiQueueMsg &msg = hcclMsgArea->commMsg.multiMsg;
    for (u32 i = 0U; i < MAX_QUE_NUM; ++i) {
        for (u32 j = 0; j < HCCL_MSG_CNT; ++j) {
            HcclCMDType type = static_cast<HcclCMDType>(msg.sendMsgs[i][j].commType.msgType);
            if (type == HcclCMDType::HCCL_CMD_INVALID || type >= HcclCMDType::HCCL_CMD_MAX) {
                continue;
            }
            HCCL_LOG_BY_LEVEL(logLevel, "SendMsg[%u/%u]: %s", i, j, GetMsgSimpleStr(msg.sendMsgs[i][j]).c_str());
        }
    }
    HCCL_LOG_BY_LEVEL(logLevel, "********* msgArea %p end print **********", hcclMsgArea);
}

u32 MC2AicpuUtils::GetBlockNum() {
    if (aicpu::GetBlockNum != nullptr) {
        return aicpu::GetBlockNum();
    } else {
        return 1U;
    }
}

u32 MC2AicpuUtils::GetBlockIdx() {
    if (aicpu::GetBlockIdx != nullptr) {
        return aicpu::GetBlockIdx();
    } else {
        return 0U;
    }
}

HcclResult MC2AicpuUtils::ThreadBarrier(u64 timeout) {
    const u32 threadNum = GetBlockNum();
    if (threadNum <= 1U) {
        return HCCL_SUCCESS;
    }
    static std::atomic<u32> threadCount{0U};
    static std::atomic<u32> round{0U};

    const u32 curRound = round.load(std::memory_order_acquire);
    if (threadCount.fetch_add(1U, std::memory_order_acq_rel) + 1U == threadNum) {
        threadCount.store(0U, std::memory_order_relaxed);
        round.fetch_add(1U, std::memory_order_release);
    } else {
        const u64 ts = GetCurCpuTimestamp();
        while (round.load(std::memory_order_acquire) == curRound) {
#ifdef __aarch64__
            __asm__ __volatile__("nop");
#endif
            CHK_PRT_RET(timeout > 0UL && GetCurCpuTimestamp() - ts > timeout,
                        HCCL_ERROR("[%s]Timeout during thread barrier, thread number %u/%u, round %u.",
                                   __func__, threadCount.load(std::memory_order_acquire), threadNum, curRound),
                        HCCL_E_AGAIN);
        }
    }
    return HCCL_SUCCESS;
}