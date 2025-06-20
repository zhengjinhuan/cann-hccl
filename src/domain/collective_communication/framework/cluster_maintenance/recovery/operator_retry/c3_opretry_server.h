/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_C3_RETRY_SERVER_H
#define HCCL_C3_RETRY_SERVER_H
#include <unordered_set>
#include "c3_opretry_base.h"

namespace hccl {
// C3_RETRY_STATE_SERVER_RUNNING，正常运行状态
class C3OpRetryServerRunning : public C3OpRetryBase {
public:
    HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) override;
protected:
    std::map<int, std::chrono::steady_clock::time_point> lastRecvTimes_;
    std::unordered_set<int> disableAgent_; // 记录已经关闭的对端, 不再轮询, 避免刷屏
};

// C3_RETRY_STATE_SERVER_RETRY_OP, 向c3_agent下发RETRY_OP_CMD
class C3OpRetryServerRetryOp : public C3OpRetryBase {
public:
    HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) override;
};

// C3_RETRY_STATE_SERVER_STOP_OP，向c3_agent下发STOP_CMD
class C3OpRetryServerStopOp : public C3OpRetryBase {
public:
    HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) override;
};

// C3_RETRY_STATE_SERVER_OP_STOPPED, 停止尝试重执行报错的OP
class C3OpRetryServerOpStopped : public C3OpRetryBase {
public:
    HcclResult ProcessEvent(C3RetryContext* c3RetryCtx) override;
};
}
#endif