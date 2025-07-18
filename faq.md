# 一、开发环境

#### 1. 在我的开发环境中还需要自行安装工具包吗？

选手环境已提前安装所有软件依赖，选手只需下载 cann-hccl 源码即可，下载方法详见 [参赛指导](./contest.md)。

#### 2. 我的开发环境是否有可能挂掉？代码会丢失吗？

有可能，但概率非常小。开发环境遇到任何问题请及时寻求赛事工作组人员帮助。

#### 3. 开发环境中的 NPU 设备会存在多支队伍共用导致资源竞争吗？

不会，每个队伍的开发环境中的 NPU 设备都是独占的，不会存在冲突。

# 二、算法开发

#### 1. execMem结构体和param结构体中都有count、inputPtr、ouputPtr变量，有什么区别？

* param中保存的是本次调用算子的数据，count是本次调用算子在一个rank上总共要存放的数据数量，inputPtr和outputPtr是起始输入输出内存块的指针。
* 由于CCL_Output buffer的大小有限，需要循环多次中转UserInput数据。每次循环的起始位置都做了一个CCL_Output大小的偏移量。所以execMem维护的是当前循环已经经过偏移的指针位置，count也是本次循环要搬运的数据数量。

#### 2. 为什么execMem.outputPtr是已经偏移后的内存指针，在跨卡搬运远端CCL_Output至本地Output时计算目的内存地址还要再加一个偏移值?

跨卡搬运远端CCL_Output至本地Output过程中计算目的内存地址公式：

```c++
dst = DeviceMem::create(execMem.outputPtr + dstRank * param.DataDes.count * unitSize, curSize);
```

* 因为execMem.outputPtr中已经加上的偏移是每个rank在output区域相对于自己上一次循环使用的地址的offset。（rank内偏移）
* 而dstRank * param.DataDes.count * unitSize是rank之间在OutputPtr区域上的相对偏移。（rank间偏移）
  
![image](img/offset_calc.jpg) 

【例】在算到rank 1在rank 0上的第二个Output指针时要先偏移Rank 0的Output 1 + Output 2 + Output 3，再偏移Rank 1的Output 1。

#### 3. 为什么allgather mesh算法实现中不需要ccl_input buffer但在rank本地搬运建链时src内存类型却是ccl input？

```c++
CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel0, opTransport[COMM_LEVEL0],
                            TransportMemType::CCL_INPUT,
                            TransportMemType::CCL_OUTPUT));
```

因为单算子模式时userinput mem就是CCL_Input buffer，图模式时这两个变量的值才有区别。

#### 4. 在跨rank搬运数据，循环遍历除本端rank外所有远端rank时如何得到每个远端rank编号？

`u32 dstRank = (level0CommInfo.localRank + round + 1) % level0CommInfo.localRankSize;`

以单机8卡，localRank是rank0为例演示计算过程，如下表所示。round从0\~6（共7次循环），恰好覆盖除自身（0）以外的所有节点（1\~7）。

| round |      计算过程       | dstRank |     含义      |
| :---: | :-----------------: | :-----: | :-----------: |
|   0   | (0 + 0 + 1) % 8 = 1 |    1    | 与节点 1 通信 |
|   1   | (0 + 1 + 1) % 8 = 2 |    2    | 与节点 2 通信 |
|   2   | (0 + 2 + 1) % 8 = 3 |    3    | 与节点 3 通信 |
|   3   | (0 + 3 + 1) % 8 = 4 |    4    | 与节点 4 通信 |
|   4   | (0 + 4 + 1) % 8 = 5 |    5    | 与节点 5 通信 |
|   5   | (0 + 5 + 1) % 8 = 6 |    6    | 与节点 6 通信 |
|   6   | (0 + 6 + 1) % 8 = 7 |    7    | 与节点 7 通信 |

#### 5. 在跨卡传输数据时，从流上在传输前后要进行前同步和后同步，目的是什么？

* 前同步：确保双方进入 “传输准备” 状态（避免一方已发送，另一方未就绪）。
* 后同步：确保数据拷贝完成后，再执行后续操作（避免竞态条件）。

#### 6. 为什么跨卡传输数据前后需要本卡的主从流都同步一次？

* 传输前：主流要通知每个从流准备开始工作。每条从流要回复主流准备好了。
* 传输后：每条从流要通知主流数据搬运结束。主流要恢复从流收到。

#### 7. 实现allreduce executor时可以继承非reduce相关类吗？

可以，按照自己的实现思路按需继承即可。

#### 8. 由于在实现算法编排功能时会用到暂未开源的HCCL平台层接口，以下是比赛可能会用到的编排接口范围

| 接口名称           |
| ------------------ |
| HcclD2DMemcpyAsync |
| HcclReduceAsync    |
| HcclReduceScatter  |
| HcclAllGather      |
| HcclReduce         |
| HcclBroadcast      |

接口详细信息请参考：
[HCCL接口列表1](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha002/API/hcclapiref/hcclcpp_07_0001.html)
[HCCL接口列表2](https://gitee.com/ascend/cann-hccl/blob/master/docs/hccl_customized_dev/HcclD2DMemcpyAsync.md)

#### 9. 在实现allreduce mesh算法时若用到HcclReduceAsync方法需注意跨rank搬运时要使用sdma协议，rdma协议暂不支持。

# 三、算法调试

#### 1. 算法分析器在检查mesh结构下带reduce的算子是否有内存冲突时可能误报。

解决方法：确认无内存冲突后手动关闭内存冲突校验功能：`checker.CloseRankMemCheck();`

详情见：[集合通信源码定制开发指南](https://gitee.com/ascend/cann-hccl/wikis/HCCL%E8%B5%84%E6%96%99%E4%B9%A6%E6%9E%B6%E6%80%BB%E8%A7%88)

#### 2. 使用算法分析器调试如何获得更多算法执行信息？怎么看？

可以在校验时把算法执行时的Task序列打印功能打开：`checker.EnableTaskPrint();`

检查以下字段是否符合预期：

* srcSlice、dstSlice：src是要被搬运的数据在哪，dst是要把数据搬到哪。上图蓝色划线表示rank 0在把本卡UserInput buffer中的数据往本卡CCL_Output buffer搬运的两次循环，绿色划线表示rank 0在把本卡CCL_Output buffer往本卡Output buffer搬运的两次循环。循环两次是由于 UserInput buffer中的数据量大于CCL_Output buffer的大小。
* BufferType：内存类型，比如UserInput/CCL_Output/Output buffer。
* offset：
  * 偏移，用于表示内存指针指向的变化。实际调试过程中出现内存越界、内存冲突原因是偏移计算错误的概率很大。
  * 可以看出绿色划线的CCL_Output buffer的offset一直是0，这是由于用于中转的CCL_Output内存地址一直是固定的。而UserInput和Output  buffer的offset一直在随循环递增，每次增加的大小就是CCL_Output的大小。
* size：内存块大小，最后一次循环的size是尾块数据。大小取决于UserInput是否能被CCL_Output整除。

#### 3. AllReduce的算法实现注意输入输出的tensor shape要一致。

假设rank 0数据为：[1, 2, 3, 4]，rank 1数据为：[5, 6, 7, 8]，
则经过allreduce后两张卡上的数据都应该是：[6, 8, 10, 12]而非[36]。（注意看初赛题的说明图）
