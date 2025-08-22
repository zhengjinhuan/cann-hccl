/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __MC2_AICPU_UTILS_H__
#define __MC2_AICPU_UTILS_H__

#include <string>
#include "aicpu_schedule/aicpu_sharder/aicpu_context.h"
#include "hccl/hccl_tiling_msg.h"
#include "hccl/hccl_msg.h"
#include "common/aicpu_hccl_def.h"
#include "hdc_pub.h"

class MC2AicpuUtils {
public:
    static int32_t GetCpuId();
    static int32_t GetCurClusterId();
    static void PrintHcclCombinOpParam(const HccCommResParamTask &commParam);
    static void PrintHcclOpResParam(const HcclOpResParam *resParam);
    static void PrintHcclCommParamDesc(const HcclCommParamDesc &desc);
    static void PrintKFCTask(const KFCTask &task);
    static void PrintTilingData(const HcclKFCTilingData &tilingData, bool errorFlag = false);
    static void PrintTilingData(const HcclApi::Mc2InitTilingInner &tilingData, bool errorFlag = false);
    static void PrintTilingData(const std::string &desc, const HcclApi::Mc2CcTilingInner &tilingData,
                                bool runFlag = false);
    static void PrintMsg(const std::string &desc, const HcclApi::HcclMsg &msg, bool runFlag = false);
    static std::string GetMsgSimpleStr(const HcclApi::HcclMsg &msg);
    static std::string GetMsgSimpleStr(u32 rankSize, const HcclApi::HcclMsgExt &msg);
    static void PrintMC2AicpuContext(const AicpuComContext &ctx, bool errorFlag = false);
    static void PrintApiBuffer(const void * const buffer, uint64_t totalSize, const std::string &desc);
    static void PrintApiBufferByMsgPos(const HcclApi::HcclMsg &msg, uint32_t msgPos);
    static void PrintBuffer(const void * const buffer, uint32_t totalSize, const std::string &desc);
    static void PrintBuffer(AicpuComContext *ctx, const AivAicpuOpParam &msgAddr);
    static HcclResult TraceProfSubmit();
    static int GetSendCnt(AicpuComContext *ctx);
    static int GetRecvCnt(AicpuComContext *ctx);
    static bool IsDebugModeEquals(const AicpuComContext &ctx, const uint8_t Mode);
    static bool NeedRecordTimeTaken(const AicpuComContext &ctx);
    static void PrintAllHcclMsgArea(HcclApi::HcclMsgArea *hcclMsgArea, u32 rankSize, bool errorFlag = false);
    static void PrintAllHcclMsgAreaForMulti(HcclApi::HcclMsgArea *hcclMsgArea, u32 rankSize, bool errorFlag = false);
    static uint32_t GenXor(HcclApi::HcclMsg *msg);
    static HcclResult Getkey(const AicpuComContext &ctx, u32 remoteRankId, const void *userAddr,
        u64 length, u32 &outKey, int32_t keyType);
    static HcclResult PostSend(const AicpuComContext &ctx, u32 remoteRankId, struct std::vector<hccl::Transport::Buffer> &remoteBuf,
        struct std::vector<hccl::Transport::Buffer> &localBuf, bool isWrite);
    static u32 GetBlockNum();
    static u32 GetBlockIdx();
    static HcclResult ThreadBarrier(u64 timeout);
};
#endif // __MC2_AICPU_UTILS_HPP__