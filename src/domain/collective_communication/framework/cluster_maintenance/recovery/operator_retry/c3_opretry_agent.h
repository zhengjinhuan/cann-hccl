/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_C3_RETRY_AGENT_H
#define HCCL_C3_RETRY_AGENT_H
#include <chrono>
#include <map>
#include <deque>
#include <string>
#include <memory>
#include <mutex>
#include "c3_opretry_base.h"
#include "task_exception_handler_pub.h"

namespace hccl {
// C3_RETRY_STATE_AGENT_RUNNING, 正常运行状态
class C3OpRetryAgentRunning : public C3OpRetryBase {
public:
    C3OpRetryAgentRunning();
    HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) override;
private:
protected:
    std::chrono::steady_clock::time_point lastPollingRetryTaskMapTime_; // 上一次轮询RetryTaskMap的时间
    std::chrono::seconds pollTimeout_; // 轮询RetryTaskMap的超时时间
};

// C3_RETRY_STATE_AGENT_OP_STOPPED, 停止尝试重执行报错的OP
class C3OpRetryAgentOpStopped : public C3OpRetryBase {
public:
    HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) override;
};

// C3_RETRY_STATE_AGENT_OP_ERROR, 非INPLACE_OP执行失败
class C3OpRetryAgentOpError : public C3OpRetryBase {
public:
    HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) override;
};
}
#endif