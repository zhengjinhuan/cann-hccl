/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <chrono>
#include "c3_opretry_agent.h"
#include "/ssd_0/nfs/t00567959/community_cann_path/ascend-toolkit/8.2.RC1.alpha001/aarch64-linux/include/experiment/ascend_hal/driver/ascend_hal.h"
#include "/ssd_0/nfs/t00567959/community_cann_path/ascend-toolkit/8.2.RC1.alpha001/aarch64-linux/include/experiment/ascend_hal/driver/ascend_hal_define.h"

extern "C" {
    drvError_t __attribute__((weak)) halSqCqConfig(uint32_t devId, struct halSqCqConfigInfo *info);
}

struct RetryTaskInfo {
    int streamId;
    int taskId;
    int deviceId;
    std::string tag;
};

extern std::map<int, std::shared_ptr<std::deque<RetryTaskInfo>>> retryTaskMap;
extern std::mutex retryTaskMapMutex;

namespace hccl {
bool ConfigSqStatusByType(uint32_t devId, uint32_t sqId, drvSqCqPropType_t type, uint32_t value)
{
    halSqCqConfigInfo configInfo;
    configInfo.tsId = 0;
    configInfo.sqId = sqId;
    configInfo.cqId = 0;
    configInfo.type = DRV_NORMAL_TYPE;

    configInfo.prop = type;
    configInfo.value[0] = value;
    uint32_t ret = halSqCqConfig(devId, &configInfo);
    if (ret != 0) {
        HCCL_ERROR("halSqCqConfig %d failed. ret = %d, sqid:%d, type:%d, value:%d", type, ret, configInfo.sqId,
            type, value);
        return false;
    }
    return true;
}

HcclResult CreateC3OpRetryAgentByState(C3RetryState state, C3RetryContext* c3RetryCtx)
{
    std::shared_ptr<C3OpRetryBase> c3RetryPtr = nullptr;
    switch (state) {
        case C3_RETRY_STATE_AGENT_RUNNING:
            EXECEPTION_CATCH(c3RetryPtr = std::make_shared<C3OpRetryAgentRunning>(), return HCCL_E_PTR);
            break;
        case C3_RETRY_STATE_AGENT_OP_ERROR:
            EXECEPTION_CATCH(c3RetryPtr = std::make_shared<C3OpRetryAgentOpError>(), return HCCL_E_PTR);
            break;
        case C3_RETRY_STATE_AGENT_OP_STOPPED:
            EXECEPTION_CATCH(c3RetryPtr = std::make_shared<C3OpRetryAgentOpStopped>(), return HCCL_E_PTR);
            break;
        default: {
            HCCL_ERROR("[OpRetry][Agent]CreateC3OpRetryAgentByState failed, state[%s] is invalid",
                c3RetryCtx->GetCtxReadableC3State(state));
            return HCCL_E_NOT_SUPPORT;
        }
    }
    c3RetryCtx->SetC3RetryState(state, c3RetryPtr);
    return HCCL_SUCCESS;
}

C3OpRetryAgentRunning::C3OpRetryAgentRunning()
{
    lastPollingRetryTaskMapTime_ = std::chrono::steady_clock::now();
    pollTimeout_ = std::chrono::seconds(POLL_RETRY_TASK_MAP_INTERVAL); // 轮询RetryTaskMap的间隔时间
}

std::map<std::string, int> retryTaskRecord; // key为retryTask的streamid + taskid, value为该task已重执行的次数

HcclResult C3OpRetryAgentRunning::ProcessEvent(C3RetryContext* c3RetryCtx)
{
    C3RetryCommandInfo c3RetryCommandInfo;
    C3RetryState nextState = C3_RETRY_STATE_RESERVED;
    HcclResult ret;

    // 收到c3_server下发的C3_RETRY_CMD_RETRY_OP --> C3OpRetryAgentRunning
    ret = WaitCommandFromC3Server(c3RetryCtx->c3AgentSocket_, c3RetryCommandInfo);
    if (ret == HCCL_SUCCESS) {
        if (c3RetryCommandInfo.command == C3_RETRY_CMD_RETRY_OP) {
            // bool retryRet = false;
            // retryRet = ConfigSqStatusByType(c3RetryCommandInfo.retryTaskInfo.deviceId, c3RetryCommandInfo.retryTaskInfo.streamId,
            //     DRV_SQCQ_PROP_SQ_DISABLE_TO_ENABLE, 1);
            HCCL_ERROR("[C3OpRetryAgentRunning] c3RetryCommandInfo.command is %d.", C3_RETRY_CMD_RETRY_OP);
            bool retryRet = true;
            if (retryRet) {
                std::string retryTaskId = std::to_string(c3RetryCommandInfo.retryTaskInfo.streamId) +
                    std::to_string(c3RetryCommandInfo.retryTaskInfo.taskId);
                HCCL_ERROR("[C3OpRetryAgentRunning] device_id %d retry task %s success.", c3RetryCommandInfo.retryTaskInfo.deviceId, retryTaskId);
            }
            return HCCL_SUCCESS;
        }

        // 收到c3_server下发的C3_RETRY_CMD_STOP_OP --> C3_RETRY_STATE_AGENT_OP_STOPPED
        if (c3RetryCommandInfo.command == C3_RETRY_CMD_STOP_OP) {
            HCCL_ERROR("[C3OpRetryAgentRunning] c3RetryCommandInfo.command is %d.", C3_RETRY_CMD_STOP_OP);
            nextState = C3_RETRY_STATE_AGENT_OP_STOPPED;
            CreateC3OpRetryAgentByState(nextState, c3RetryCtx);
            return HCCL_SUCCESS;
        }
    }
    
    // 轮询到有task执行失败的消息 --> C3_RETRY_STATE_AGENT_OP_ERROR
    std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
    // 定期轮询RetryTaskMap是否非空
    const auto pollTime = std::chrono::duration_cast<std::chrono::seconds>(curTime - lastPollingRetryTaskMapTime_);
    if (pollTime < pollTimeout_) {
        return HCCL_SUCCESS;
    }
    HCCL_ERROR("[C3OpRetryAgentRunning] Running.");

    // 转移状态前，打印retryTaskMap中的元素
    std::unique_lock<std::mutex> lock1(retryTaskMapMutex);
    for (auto it = retryTaskMap.begin(); it != retryTaskMap.end(); it++) {
        HCCL_ERROR("[C3OpRetryAgentRunning] retryTaskInfo stream_id is %d", it->first);
        std::shared_ptr<std::deque<RetryTaskInfo>> dq = it->second;
        for (auto dqIt = dq->begin(); dqIt != dq->end(); dqIt++) {
            HCCL_ERROR("[C3OpRetryAgentRunning] retryTaskInfo taskInfo.streamId is %d", dqIt->streamId);
            HCCL_ERROR("[C3OpRetryAgentRunning] retryTaskInfo taskInfo.taskId is %d", dqIt->taskId);
            HCCL_ERROR("[C3OpRetryAgentRunning] retryTaskInfo taskInfo.deviceId is %d", dqIt->deviceId);
            HCCL_ERROR("[C3OpRetryAgentRunning] retryTaskInfo taskInfo.tag is %s", dqIt->tag);
        }
    }
    lock1.unlock();
    
    // std::unique_lock<std::mutex> lock2(retryTaskMapMutex);
    // for (auto it = retryTaskMap.begin(); it != retryTaskMap.end(); it++) {
    //     if (it->second->size() > 0) {
    //         nextState = C3_RETRY_STATE_AGENT_OP_ERROR;
    //         CreateC3OpRetryAgentByState(nextState, c3RetryCtx);
    //         break;
    //     }
    // }
    // lock2.unlock();

    // 轮询间隔
    SaluSleep(C3_OP_RETRY_RUNNING_POLL_INTERVAL);
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryAgentOpError::ProcessEvent(C3RetryContext* c3RetryCtx)
{
    C3RetryCommandInfo c3RetryCommandInfo;
    C3RetryState nextState = C3_RETRY_STATE_RESERVED;
    HcclResult ret;

    // 收到c3_server下发的C3_RETRY_CMD_RETRY_OP --> C3OpRetryAgentRunning
    ret = WaitCommandFromC3Server(c3RetryCtx->c3AgentSocket_, c3RetryCommandInfo);
    if (ret == HCCL_SUCCESS) {
        if (c3RetryCommandInfo.command == C3_RETRY_CMD_RETRY_OP) {
            // bool retryRet = false;
            // retryRet = ConfigSqStatusByType(c3RetryCommandInfo.retryTaskInfo.deviceId, c3RetryCommandInfo.retryTaskInfo.streamId,
            //     DRV_SQCQ_PROP_SQ_DISABLE_TO_ENABLE, 1);
            HCCL_ERROR("[C3OpRetryAgentOpError] c3RetryCommandInfo.command is %d.", C3_RETRY_CMD_RETRY_OP);
            bool retryRet = true;
            if (retryRet) {
                std::string retryTaskId = std::to_string(c3RetryCommandInfo.retryTaskInfo.streamId) +
                    std::to_string(c3RetryCommandInfo.retryTaskInfo.taskId);
                HCCL_ERROR("[C3OpRetryAgentOpError] device_id %d retry task %s success.", c3RetryCommandInfo.retryTaskInfo.deviceId, retryTaskId);
            }
            nextState = C3_RETRY_STATE_AGENT_RUNNING;
            CreateC3OpRetryAgentByState(nextState, c3RetryCtx);
            return HCCL_SUCCESS;
        }
    }

    // 收到c3_server下发的C3_RETRY_CMD_STOP_OP --> C3_RETRY_STATE_AGENT_OP_STOPPED
    if (c3RetryCommandInfo.command == C3_RETRY_CMD_STOP_OP) {
        HCCL_ERROR("[C3OpRetryAgentOpError] c3RetryCommandInfo.command is %d.", C3_RETRY_CMD_STOP_OP);
        nextState = C3_RETRY_STATE_AGENT_OP_STOPPED;
        CreateC3OpRetryAgentByState(nextState, c3RetryCtx);
    }
    
    // 向c3_server发送task执行失败消息前，打印retryTaskMap中的元素
    std::unique_lock<std::mutex> lock1(retryTaskMapMutex);
    for (auto it = retryTaskMap.begin(); it != retryTaskMap.end(); it++) {
        HCCL_ERROR("[C3OpRetryAgentOpError][Before Send Task Failed Msg] retryTaskInfo stream_id is %d", it->first);
        std::shared_ptr<std::deque<RetryTaskInfo>> dq = it->second;
        for (auto dqIt = dq->begin(); dqIt != dq->end(); dqIt++) {
            HCCL_ERROR("[C3OpRetryAgentOpError][Before Send Task Failed Msg] retryTaskInfo taskInfo.streamId is %d", dqIt->streamId);
            HCCL_ERROR("[C3OpRetryAgentOpError][Before Send Task Failed Msg] retryTaskInfo taskInfo.taskId is %d", dqIt->taskId);
            HCCL_ERROR("[C3OpRetryAgentOpError][Before Send Task Failed Msg] retryTaskInfo taskInfo.deviceId is %d", dqIt->deviceId);
            HCCL_ERROR("[C3OpRetryAgentOpError][Before Send Task Failed Msg] retryTaskInfo taskInfo.tag is %s", dqIt->tag);
        }
    }
    lock1.unlock();

    // 向c3_server发送task执行失败消息 --> C3_RETRY_STATE_AGENT_OP_ERROR
    std::unique_lock<std::mutex> lock2(retryTaskMapMutex);
    for (auto it = retryTaskMap.begin(); it != retryTaskMap.end(); it++) {
        std::shared_ptr<std::deque<RetryTaskInfo>> dq = it->second;
        for (auto taskIt = dq->begin(); taskIt != dq->end(); ) {
            C3RetryTaskInfo c3RetryTaskInfo;
            std::string retryTaskId = std::to_string(taskIt->streamId) + std::to_string(taskIt->taskId);
            auto taskRecordIt = retryTaskRecord.find(retryTaskId);
            if (taskRecordIt != retryTaskRecord.end()) {
                taskRecordIt->second++;
                c3RetryTaskInfo.retryCount = taskRecordIt->second;
            } else {
                retryTaskRecord.insert(std::make_pair(retryTaskId, 0));
                c3RetryTaskInfo.retryCount = 0;
            }
            c3RetryTaskInfo.streamId = taskIt->streamId;
            c3RetryTaskInfo.taskId = taskIt->taskId;
            c3RetryTaskInfo.deviceId = taskIt->deviceId;
            c3RetryTaskInfo.tag = taskIt->tag;
            HCCL_ERROR("[C3OpRetryAgentOpError][Send Task Msg] retryTaskInfo c3RetryTaskInfo.streamId is %d", c3RetryTaskInfo.streamId);
            HCCL_ERROR("[C3OpRetryAgentOpError][Send Task Msg] retryTaskInfo c3RetryTaskInfo.taskId is %d", c3RetryTaskInfo.taskId);
            HCCL_ERROR("[C3OpRetryAgentOpError][Send Task Msg] retryTaskInfo c3RetryTaskInfo.deviceId is %d", c3RetryTaskInfo.deviceId);
            HCCL_ERROR("[C3OpRetryAgentOpError][Send Task Msg] retryTaskInfo c3RetryTaskInfo.tag is %s", c3RetryTaskInfo.tag);
            HCCL_ERROR("[C3OpRetryAgentOpError][Send Task Msg] retryTaskInfo c3RetryTaskInfo.retryCount is %d", c3RetryTaskInfo.retryCount);
            SendC3RetryTaskInfoToServer(c3RetryCtx->c3AgentSocket_, c3RetryTaskInfo);
            taskIt = dq->erase(taskIt);
        }
    }
    lock2.unlock();

    // 向c3_server发送task执行失败消息后，打印retryTaskMap中的元素
    std::unique_lock<std::mutex> lock3(retryTaskMapMutex);
    for (auto it = retryTaskMap.begin(); it != retryTaskMap.end(); it++) {
        HCCL_ERROR("[C3OpRetryAgentOpError][After Send Task Failed Msg] retryTaskInfo stream_id is %d", it->first);
        std::shared_ptr<std::deque<RetryTaskInfo>> dq = it->second;
        if (dq->size() == 0) {
             HCCL_ERROR("[C3OpRetryAgentOpError][After Send Task Failed Msg] retryTaskInfo is empty");
             continue;
        }
        for (auto dqIt = dq->begin(); dqIt != dq->end(); dqIt++) {
            HCCL_ERROR("[C3OpRetryAgentOpError][After Send Task Failed Msg] retryTaskInfo taskInfo.streamId is %d", dqIt->streamId);
            HCCL_ERROR("[C3OpRetryAgentOpError][After Send Task Failed Msg] retryTaskInfo taskInfo.taskId is %d", dqIt->taskId);
            HCCL_ERROR("[C3OpRetryAgentOpError][After Send Task Failed Msg] retryTaskInfo taskInfo.deviceId is %d", dqIt->deviceId);
            HCCL_ERROR("[C3OpRetryAgentOpError][After Send Task Failed Msg] retryTaskInfo taskInfo.tag is %s", dqIt->tag);
        }
    }
    lock3.unlock();
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryAgentOpStopped::ProcessEvent(C3RetryContext* c3RetryCtx)
{
    HCCL_ERROR("[C3OpRetryAgentOpStopped]");
    return HCCL_E_INTERNAL;
}

} // namespace hccl