/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef C3_OPRETRY_BASE_H
#define C3_OPRETRY_BASE_H
#include "c3_op_retry_pub.h"
#include "hccl_op_retry_pub.h"

namespace hccl {    
constexpr int POLL_RETRY_TASK_MAP_INTERVAL = 1; // 轮询RetryTaskMap的间隔时间
constexpr int C3_OP_RETRY_RUNNING_POLL_INTERVAL = 100000; // 重执行状态轮询状态的间隔, 单位us
constexpr int C3_OP_RETRY_KEEP_INTERVAL = 1; // 保活时间间隔, 单位s
constexpr int C3_OP_RETRY_SEND_RECV_TIMEOUT = 205; // 发送和接收的超时时间, 单位s

class C3RetryContext;

class C3OpRetryBase {
public:
    virtual HcclResult Handle(C3RetryContext* c3RetryCtx);
    virtual HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) = 0;

    C3OpRetryBase() {};
    virtual ~C3OpRetryBase() {};
protected:
    HcclResult WaitCommandFromC3Server(std::shared_ptr<HcclSocket> socket, C3RetryCommandInfo &c3RetryCommandInfo);
    HcclResult SendC3RetryTaskInfoToServer(std::shared_ptr<HcclSocket> socket, C3RetryTaskInfo &c3RetryTaskInfo);
    HcclResult WaitC3RetryTaskInfoFromAgent(std::shared_ptr<HcclSocket> socket, C3RetryTaskInfo &c3RetryTaskInfo);
    HcclResult SendCommandToC3Agent(std::shared_ptr<HcclSocket> socket, C3RetryCommandInfo &c3RetryCommandInfo);
private:
    HcclResult Send(std::shared_ptr<HcclSocket> socket, void *data, u64 size);
    HcclResult Recv(std::shared_ptr<HcclSocket> socket, void *data, u64 size);
};

using C3AgentRetryInfo = struct HcclC3RetryInfoDef {
    std::shared_ptr<HcclSocket> socket{nullptr};
    C3RetryTaskInfo c3RetryTaskInfo;
};

inline const char *GetReadableC3State(C3RetryState c3RetryState) {
    auto it = C3_RETRY_STATE_STR_MAP.find(c3RetryState);
    return (it != C3_RETRY_STATE_STR_MAP.end()) ? it->second.c_str() : "unkown state";
}

inline const char *GetReadableC3Cmd(C3RetryCommand c3RetryCommand) {
    auto it = C3_RETRY_COMMAND_STR_MAP.find(c3RetryCommand);
    return (it != C3_RETRY_COMMAND_STR_MAP.end()) ? it->second.c_str() : "unkown cmd";
}

class C3RetryContext {
public:
    // C3Agent状态机，上下文初始化
    C3RetryContext(const std::string& group, std::shared_ptr<HcclSocket> socket, std::shared_ptr<HcclOpStreamRes> opStreamPtr,
        std::shared_ptr<C3OpRetryBase> c3RetryBase, const OpRetryAgentInfo& agentInfo):
        group_(group), c3AgentSocket_(socket), c3OpStreamPtr_(opStreamPtr), c3RetryBase_(c3RetryBase), isRootRetryCtx_(false)
    {
        rankId_ = agentInfo.userRank;
        deviceLogicId_ = agentInfo.deviceLogicId;
    }

    // C3Server状态机，上下文初始化
    C3RetryContext(std::map<u32, std::shared_ptr<HcclSocket> > &sockets,
        std::shared_ptr<C3OpRetryBase> c3RetryBase, const OpRetryAgentInfo& agentInfo) :
        c3RetryBase_(c3RetryBase), isRootRetryCtx_(true)
    {
        for (auto it = sockets.begin(); it != sockets.end(); ++it) {
            C3AgentRetryInfo tempAgentInfo;
            tempAgentInfo.socket = it->second;
            c3ServerSockets_.insert(std::make_pair(it->first, std::move(tempAgentInfo)));
        }
        rankId_ = agentInfo.userRank;
    }

    C3RetryState GetC3RetryState() {
        return c3State_;
    }

    void SetC3RetryState(C3RetryState nextC3State, std::shared_ptr<C3OpRetryBase> c3RetryBase) {
        HCCL_RUN_INFO("[C3OpRetry][%s]State Transfer, cur state %s, next state %s",
            GetCtxOpC3RetryMachineType(), GetCtxReadableC3State(c3State_), GetCtxReadableC3State(nextC3State));
        c3State_ = nextC3State;
        c3RetryBase_ = c3RetryBase;
    }

    // 外部接口调用Request()
    HcclResult Request() {
        CHK_SMART_PTR_NULL(c3RetryBase_);
        return c3RetryBase_->Handle(this);
    }

    int GetRankId() {
        return rankId_;
    }

    inline const char *GetCtxReadableC3State(C3RetryState c3RetryState) {
        auto it = C3_RETRY_STATE_STR_MAP.find(c3RetryState);
        return (it != C3_RETRY_STATE_STR_MAP.end()) ? it->second.c_str() : "unkown state";
    }

    inline const char *GetCtxReadableC3Cmd(C3RetryCommand c3RetryCommand) {
        auto it = C3_RETRY_COMMAND_STR_MAP.find(c3RetryCommand);
        return (it != C3_RETRY_COMMAND_STR_MAP.end()) ? it->second.c_str() : "unkown cmd";
    }

    const char *GetCtxOpC3RetryMachineType() const {
        std::string ctxType = isRootRetryCtx_ ? "Server" : "Agent";
        return ctxType.c_str();
    }

    std::string group_ = "";
    int deviceLogicId_ = INVALID_INT;
    int rankId_ = INVALID_UINT;

    // agent状态机储存信息
    std::shared_ptr<HcclSocket> c3AgentSocket_ = nullptr;
    std::shared_ptr<HcclOpStreamRes> c3OpStreamPtr_ = nullptr;

    // server状态机储存信息
    std::map<int, C3AgentRetryInfo> c3ServerSockets_;
    std::vector<int> needRetryServerRanks_;
private:
    std::shared_ptr<C3OpRetryBase> c3RetryBase_ = nullptr;
    C3RetryState c3State_ = C3_RETRY_STATE_RESERVED;
    bool isRootRetryCtx_ = false;
};
}
#endif