/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "c3_opretry_server.h"

namespace hccl {
C3RetryTaskInfo curC3RetryTaskInfo;

HcclResult CreateC3OpRetryServerByState(C3RetryState state, C3RetryContext* c3RetryCtx)
{
    std::shared_ptr<C3OpRetryBase> c3RetryPtr = nullptr;
    switch (state) {
        case C3_RETRY_STATE_SERVER_RUNNING:
            EXECEPTION_CATCH(c3RetryPtr = std::make_shared<C3OpRetryServerRunning>(), return HCCL_E_PTR);
            break;
        case C3_RETRY_STATE_SERVER_RETRY_OP:
            EXECEPTION_CATCH(c3RetryPtr = std::make_shared<C3OpRetryServerRetryOp>(), return HCCL_E_PTR);
            break;
        case C3_RETRY_STATE_SERVER_STOP_OP:
            EXECEPTION_CATCH(c3RetryPtr = std::make_shared<C3OpRetryServerStopOp>(), return HCCL_E_PTR);
            break;
        case C3_RETRY_STATE_SERVER_OP_STOPPED:
            EXECEPTION_CATCH(c3RetryPtr = std::make_shared<C3OpRetryServerOpStopped>(), return HCCL_E_PTR);
            break;
        default: {
            HCCL_ERROR("[C3OpRetry][Server]CreateC3OpRetryServerByState failed, state[%s] is invalid",
                GetReadableC3State(state));
            return HCCL_E_NOT_SUPPORT;
        }
    }
    c3RetryCtx->SetC3RetryState(state, c3RetryPtr);
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryServerRunning::ProcessEvent(C3RetryContext* c3RetryCtx)
{
    C3RetryState nextState = C3_RETRY_STATE_RESERVED;

    const std::chrono::seconds timeout = std::chrono::seconds(C3_OP_RETRY_KEEP_INTERVAL);
    for (auto &it : c3RetryCtx->c3ServerSockets_) {
        const int &agentId = it.first;
        // 若对端已经关闭，则不再轮询
        if (disableAgent_.find(agentId) != disableAgent_.end()) {
            continue;
        }
        // 记录时间, 检测和对端上一次通信时间是否超过保活时间
        std::chrono::steady_clock::time_point curTime = std::chrono::steady_clock::now();
        if (lastRecvTimes_.find(agentId) == lastRecvTimes_.end()) {
            lastRecvTimes_.insert(std::make_pair(agentId, curTime));
        }
        // 轮询接收agent状态机信息
        HcclResult ret = WaitC3RetryTaskInfoFromAgent(it.second.socket, it.second.c3RetryTaskInfo);
        if (ret == HCCL_SUCCESS) {
            HCCL_ERROR("[C3OpRetryServerRunning] c3RetryTaskInfo.streamId is %d", it.second.c3RetryTaskInfo.streamId);
            HCCL_ERROR("[C3OpRetryServerRunning] c3RetryTaskInfo.taskId is %d", it.second.c3RetryTaskInfo.taskId);
            HCCL_ERROR("[C3OpRetryServerRunning] c3RetryTaskInfo.deviceId is %d", it.second.c3RetryTaskInfo.deviceId);
            HCCL_ERROR("[C3OpRetryServerRunning] c3RetryTaskInfo.tag is %s", it.second.c3RetryTaskInfo.tag);
            HCCL_ERROR("[C3OpRetryServerRunning] c3RetryTaskInfo.retryCount is %d", it.second.c3RetryTaskInfo.retryCount);

            if (it.second.c3RetryTaskInfo.retryCount < 3) {
                // 收到c3_agent发送的task执行失败或者重执行1次或2次失败的消息 --> C3_RETRY_STATE_SERVER_RETRY_OP
                curC3RetryTaskInfo = it.second.c3RetryTaskInfo; // 搞个队列。agent收到命令之后，还要再去查一下retryMap。
                nextState = C3_RETRY_STATE_SERVER_RETRY_OP;
                CHK_RET(CreateC3OpRetryServerByState(nextState, c3RetryCtx));
                return HCCL_SUCCESS;
            } else {
                // 收到c3_agent发送的task重执行3次失败的消息 --> C3_RETRY_STATE_SERVER_STOP_OP
                curC3RetryTaskInfo = it.second.c3RetryTaskInfo;
                nextState = C3_RETRY_STATE_SERVER_STOP_OP;
                CHK_RET(CreateC3OpRetryServerByState(nextState, c3RetryCtx));
                return HCCL_SUCCESS;
            }
        } else if (ret == HCCL_E_AGAIN) { // 未接收到数据
            // 校验是否超时
            const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(curTime - lastRecvTimes_[agentId]);
            if (elapsed > timeout) {
                HCCL_WARNING("[C3OpRetry][Server]C3OpRetryServerRunning Recv Retry Frame from AgentId[%u] timeout",
                    agentId);
                lastRecvTimes_[agentId] = curTime;
            }
        } else { // 接收数据失败
            disableAgent_.insert(agentId);
            HCCL_RUN_INFO("[C3OpRetry][Server]C3OpRetryServerRunning WaitResponse from AgentId[%u] fail, ret[%u]", agentId, ret);
        }
    }

    // 轮询间隔
    SaluSleep(C3_OP_RETRY_RUNNING_POLL_INTERVAL);
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryServerRetryOp::ProcessEvent(C3RetryContext* c3RetryCtx)
{
    // 向c3_agent下发C3_RETRY_CMD_RETRY_OP --> C3_RETRY_STATE_SERVER_RUNNING
    C3RetryState nextState = C3_RETRY_STATE_RESERVED;
    for (auto rank : c3RetryCtx->needRetryServerRanks_) {
        C3RetryCommandInfo c3RetryCommandInfo;
        c3RetryCommandInfo.command = C3_RETRY_CMD_RETRY_OP;
        c3RetryCommandInfo.retryTaskInfo = curC3RetryTaskInfo;
        HcclResult ret = SendCommandToC3Agent(c3RetryCtx->c3ServerSockets_[rank].socket, c3RetryCommandInfo);
        CHK_PRT_RET(ret != HCCL_SUCCESS,
            HCCL_ERROR("[C3OpRetry][Server]SendCommandToC3Agent C3_RETRY_CMD_RETRY_OP fail, dst_rank is %d", rank),
            ret);
    }
    nextState = C3_RETRY_STATE_SERVER_RUNNING;
    CHK_RET(CreateC3OpRetryServerByState(nextState, c3RetryCtx));
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryServerStopOp::ProcessEvent(C3RetryContext* c3RetryCtx)
{
    // 向c3_agent下发C3_RETRY_CMD_STOP_OP --> C3_RETRY_STATE_SERVER_OP_STOPPED
    C3RetryState nextState = C3_RETRY_STATE_RESERVED;
    for (auto rank : c3RetryCtx->needRetryServerRanks_) {
        C3RetryCommandInfo c3RetryCommandInfo;
        c3RetryCommandInfo.command = C3_RETRY_CMD_STOP_OP;
        c3RetryCommandInfo.retryTaskInfo = curC3RetryTaskInfo;
        HcclResult ret = SendCommandToC3Agent(c3RetryCtx->c3ServerSockets_[rank].socket, c3RetryCommandInfo);
        CHK_PRT_RET(ret != HCCL_SUCCESS,
            HCCL_ERROR("[C3OpRetry][Server]SendCommandToC3Agent C3_RETRY_CMD_STOP_OP fail, dst_rank is %d", rank),
            ret);
    }
    nextState = C3_RETRY_STATE_SERVER_OP_STOPPED;
    CHK_RET(CreateC3OpRetryServerByState(nextState, c3RetryCtx));
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryServerOpStopped::ProcessEvent(C3RetryContext* c3RetryCtx)
{
    HCCL_ERROR("[C3OpRetryServerOpStopped]");
    return HCCL_E_PTR;
}

}