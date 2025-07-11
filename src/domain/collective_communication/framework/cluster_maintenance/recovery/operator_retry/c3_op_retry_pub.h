/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_C3_OP_RETRY_PUB_H
#define HCCL_C3_OP_RETRY_PUB_H

#include <map>
#include <string>

namespace hccl {
typedef enum {
    // server状态
    C3_RETRY_STATE_SERVER_RUNNING = 0,
    C3_RETRY_STATE_SERVER_RETRY_OP,
    C3_RETRY_STATE_SERVER_STOP_OP,
    C3_RETRY_STATE_SERVER_OP_STOPPED,

    // agent状态
    C3_RETRY_STATE_AGENT_RUNNING,
    C3_RETRY_STATE_AGENT_OP_ERROR,
    C3_RETRY_STATE_AGENT_OP_STOPPED,

    C3_RETRY_STATE_RESERVED,
} C3RetryState;

const std::map<C3RetryState, std::string> C3_RETRY_STATE_STR_MAP {
    // server状态
    {C3_RETRY_STATE_SERVER_RUNNING, "C3_RETRY_STATE_SERVER_RUNNING"},
    {C3_RETRY_STATE_SERVER_RETRY_OP, "C3_RETRY_STATE_SERVER_RETRY_OP"},
    {C3_RETRY_STATE_SERVER_STOP_OP, "C3_RETRY_STATE_SERVER_STOP_OP"},
    {C3_RETRY_STATE_SERVER_OP_STOPPED, "C3_RETRY_STATE_SERVER_OP_STOPPED"},

    // agent状态
    {C3_RETRY_STATE_AGENT_RUNNING, "C3_RETRY_STATE_AGENT_RUNNING"},
    {C3_RETRY_STATE_AGENT_OP_ERROR, "C3_RETRY_STATE_AGENT_OP_ERROR"},
    {C3_RETRY_STATE_AGENT_OP_STOPPED, "C3_RETRY_STATE_AGENT_OP_STOPPED"},

    {C3_RETRY_STATE_RESERVED, "C3_RETRY_STATE_RESERVED"}
};

typedef enum {
    C3_RETRY_CMD_RETRY_OP = 0,
    C3_RETRY_CMD_STOP_OP
} C3RetryCommand;

const std::map<C3RetryCommand, std::string> C3_RETRY_COMMAND_STR_MAP {
    {C3_RETRY_CMD_RETRY_OP, "C3_RETRY_CMD_RETRY_OP"},
    {C3_RETRY_CMD_STOP_OP, "C3_RETRY_CMD_STOP_OP"}
};

struct C3RetryTaskInfo {
    int streamId;
    int taskId;
    int deviceId;
    std::string tag;
    int retryCount;
};

struct C3RetryCommandInfo {
    C3RetryCommand command;
    C3RetryTaskInfo retryTaskInfo;
};
}
#endif