/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "c3_opretry_base.h"

namespace hccl {
HcclResult C3OpRetryBase::Handle(C3RetryContext* c3RetryCtx)
{
    HcclResult ret = ProcessEvent(c3RetryCtx);
    if (ret != HCCL_SUCCESS) {
        HCCL_ERROR("C3OpRetryBase::Handle Error.");
    }
    return ret;
}

HcclResult C3OpRetryBase::Recv(std::shared_ptr<HcclSocket> socket, void *data, u64 totalSize)
{
    const auto start = std::chrono::steady_clock::now();
    const std::chrono::seconds timeout = std::chrono::seconds(C3_OP_RETRY_SEND_RECV_TIMEOUT);

    u64 recvSize = 0;
    while (true) {
        // 超时判断
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start);
        CHK_PRT_RET(elapsed > timeout,
            HCCL_ERROR("[OpRetry]Recv timeout, data[%p], recvSize[%llu Byte], totalSize[%llu Byte]", data, recvSize, totalSize),
            HCCL_E_TIMEOUT);

        u64 compSize = 0; // 本次接收到的长度
        u64 resetSize = totalSize - recvSize; // 待接收长度
        void* recvPtr = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(data) + recvSize);
        HcclResult ret = socket->IRecv(recvPtr, resetSize, compSize);
        CHK_PRT_RET(ret != HCCL_SUCCESS, , ret);

        recvSize += compSize;
        if (recvSize == 0) { // 未收到数据
            return HCCL_E_AGAIN;
        } else if (recvSize < totalSize) { // 数据未接收完, 继续等待该对端
            HCCL_DEBUG("[OpRetry]Recv not complete, recvSize[%llu Byte], totalSize[%llu Byte]",
                recvSize, totalSize);
            SaluSleep(C3_OP_RETRY_SEND_RECV_TIMEOUT);
            continue;
        } else { // 数据接收完成
            return HCCL_SUCCESS;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryBase::Send(std::shared_ptr<HcclSocket> socket, void *data, u64 size)
{
    HCCL_DEBUG("[OpRetry][Send]start, para: data[%p], size[%llu Byte]", data, size);
    const auto start = std::chrono::steady_clock::now();
    const std::chrono::seconds timeout = std::chrono::seconds(C3_OP_RETRY_SEND_RECV_TIMEOUT);

    u64 restSize = size; // 待发送数据长度
    while (true) {
        u64 sendDis = size - restSize;
        void* dataPtr = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(data) + sendDis);
        /* 获取当前时间，如果耗时超过timeout，则返回错误 */
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start);
        CHK_PRT_RET(elapsed > timeout,
            HCCL_WARNING("Send fail, Wait timeout for sockets send, dataPtr[%p], restSize[%llu Byte]", dataPtr, restSize),
            HCCL_E_TIMEOUT);

        u64 compSize = 0; // 本次发送数据长度
        HcclResult ret = socket->ISend(dataPtr, restSize, compSize);
        CHK_PRT_RET(ret != HCCL_SUCCESS,
            HCCL_WARNING("Send fail, dataPtr[%p], restSize[%llu Byte], compSize[%llu]", dataPtr, restSize, compSize), ret);

        if (restSize == compSize) { // 数据发送完成
            HCCL_DEBUG("OpRetryBase send end");
            return HCCL_SUCCESS;
        } else if (restSize < compSize) {
            HCCL_ERROR("Send fail, restSize[%llu Byte], compSize[%llu Byte]", restSize, compSize);
            return HCCL_E_TCP_TRANSFER;
        }
        restSize -= compSize;
    }
    return HCCL_SUCCESS;
}

HcclResult C3OpRetryBase::WaitCommandFromC3Server(std::shared_ptr<HcclSocket> socket, C3RetryCommandInfo &c3RetryCommandInfo)
{
    HcclResult ret = Recv(socket, &c3RetryCommandInfo, sizeof(c3RetryCommandInfo));
    if (ret == HCCL_SUCCESS) {
        HCCL_ERROR("[C3OpRetry]WaitCommand success, command[%s]", GetReadableC3Cmd(c3RetryCommandInfo.command));
    }
    return ret;
}

HcclResult C3OpRetryBase::SendC3RetryTaskInfoToServer(std::shared_ptr<HcclSocket> socket, C3RetryTaskInfo &c3RetryTaskInfo)
{
    HcclResult ret = Send(socket, &c3RetryTaskInfo, sizeof(c3RetryTaskInfo));
    if (ret == HCCL_SUCCESS) {
        HCCL_ERROR("[C3OpRetry]SendC3RetryTaskInfoToServer success.");
    }
    return ret;
}

HcclResult C3OpRetryBase::WaitC3RetryTaskInfoFromAgent(std::shared_ptr<HcclSocket> socket, C3RetryTaskInfo &c3RetryTaskInfo)
{
    HcclResult ret = Recv(socket, &c3RetryTaskInfo, sizeof(c3RetryTaskInfo));
    if (ret == HCCL_SUCCESS) {
        HCCL_ERROR("[C3OpRetry]WaitC3RetryTaskInfoFromAgent success.");
    }
    return ret;
}

HcclResult C3OpRetryBase::SendCommandToC3Agent(std::shared_ptr<HcclSocket> socket, C3RetryCommandInfo &c3RetryCommandInfo)
{
    HcclResult ret = Send(socket, &c3RetryCommandInfo, sizeof(c3RetryCommandInfo));
    if (ret == HCCL_SUCCESS) {
        HCCL_ERROR("[C3OpRetry]SendCommandToC3Agent success, command[%s]", GetReadableC3Cmd(c3RetryCommandInfo.command));
    }
    return ret;
}
}