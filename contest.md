# HCCL 通信库创新大赛操作指导

## 0. 赛前须知

### 0.0 决赛题目

![image](img/final_round_question.jpg)

> 【注意】由于 0 卡与 1 卡、1 卡与 2 卡之间无法直接通信，选手在返回的建链请求中请勿包含 0-1、1-2 卡之间的链路

### 0.1 技能要求

1. 熟悉 C++14 编程语言
2. 了解 GDB、LLDB 等调试工具
3. 了解 VSCode、CLion 等 IDE 开发工具
4. 了解 AllReduce 等集合通信原语

### 0.2 资料

HCCL 资料：

- [昇腾社区官网][1]
- [HCCL主页——昇腾社区][2]
- [HCCL概述——昇腾社区][3]
- [集合通信原语——昇腾社区][4]
- [HCCL代码仓][5]
- [HCCL Wiki][6]

定制算法开发指南：

1. [HCCL源码定制开发指南][7]
2. [AllGather 定制算法实现][8]
3. [HCCL 通信库创新大赛参赛 FAQ](./faq.md)

[1]: https://www.hiascend.com
[2]: https://www.hiascend.com/hccl
[3]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha003/hccl/hcclug/hcclug_000001.html
[4]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha003/hccl/hcclug/hcclug_000004.html
[5]: https://gitee.com/ascend/cann-hccl
[6]: https://gitee.com/ascend/cann-hccl/wikis
[7]: https://gitee.com/ascend/cann-hccl/blob/master/docs/hccl_customized_dev/README.md
[8]: https://gitee.com/ascend/cann-hccl/pulls/64

### 0.3 评分标准

组委会将从功能、性能、代码风格 3 个维度对参赛代码进行综合评测，评测公式：

- 15 分功能分：15 个算法分析器用例，每个 1 分，通过得 1 分，不通过得 0 分

    > 5 种数据量：1k/1m/64m/1g/4g，3 种数据格式：int8/fp16/fp32

- 75 分性能分：3 个 HCCLTest 用例，每个 25 分，不通过得 0 分，通过则按照性能计分，性能最佳得满分，按照排名依次递减

    > 3 种数据量：1k/1m/1g，1 种数据格式：fp32
    >
    > 性能标准：基于 HCCLTest 工具测试的带宽使用量（字段：`alg_bandwidth(GB/s)`）作为评判标准，数值越高越好

- 10 分主观分：代码风格

> 【注意】验证方法详见 [算法分析器验证](#71-算法分析器验证)、[HCCLTest工具验证](#72-hccltest-工具验证)

## 1. 登录环境

选手开发环境信息将通过邮件的方式发送至队长邮箱，队伍成员可通过 SSH 进入选手开发环境：

```bash
ssh root@ip -p port
```

## 2. 环境目录

选手开发环境是运行在物理机上的 Docker 容器，目录结构如下：

```
|-- /dev
|   |-- davinci0                      # NPU1
|   |-- davinci1                      # NPU2
|   |-- davinci2                      # NPU3
|   |-- davinci3                      # NPU4
|   |-- davinci4                      # NPU5
|   |-- davinci5                      # NPU6
|   |-- davinci6                      # NPU7
|   `-- davinci7                      # NPU8
|-- /usr/local/Ascend
|   `-- driver                        # NPU 驱动安装目录
|-- /home/hccluser/Ascend
|   |-- ascend-toolkit                # CANN Toolkit 安装目录
|   `-- ascend_cann_install.info      # CANN 安装信息
`-- /home/hccluser
    |-- cann-hccl                     # HCCL 代码仓（选手需自行下载）
    |-- mpich                         # MPICH 安装目录
    `-- nlohmann_json                 # nlohmann json inclue 目录
```

## 3. 软件版本

> 【注意】
> 
> 1. 选手开发环境中已安装下列软件依赖
> 2. 最终评测环境的软件版本与选手开发环境一致

- gcc 11.4.0
- g++ 11.4.0
- make 4.3
- cmake 3.22.1
- mpich 3.2.1
- CANN Toolkit 8.2.RC1.alpha003
- CANN Community SDK 8.2.RC1.alpha003

## 4. 代码开发

### 4.1 下载代码

> 【注意】选手只需下载 [ascend/cann-hccl](https://gitee.com/ascend/cann-hccl.git) 代码仓即可，编译运行所需全部依赖已提前安装

```bash
cd /home/hccluser

git clone https://gitee.com/ascend/cann-hccl.git -b r1.5.3
```

### 4.2 IDE 远程开发

推荐选手基于 VSCode、CLion 等 IDE，通过 SSH 连接开发环境进行远程开发，参考文档：

- [VSCode 使用 SSH 远程开发](https://code.visualstudio.com/docs/remote/ssh)
- [CLion 使用 SSH 远程开发](https://www.jetbrains.com/help/clion/remote-development.html)

### 4.3 定制算法开发

在 HCCL 软件架构中，`Operator` 负责算法选择，`Exeutor` 负责算法编排。为简化流程，选手只需实现以下内容：

1. [custom_all_reduce_operator.cc](src/domain/collective_communication/algorithm/impl/operator/custom_all_reduce_operator.cc) 中编写算法选择逻辑
2. [coll_custom_small_all_reduce_mesh_executor.cc](src/domain/collective_communication/algorithm/impl/coll_executor/coll_all_reduce/coll_custom_small_all_reduce_mesh_executor.cc) 中编写小数据量（1K）场景的 AllReduce 算法
3. [coll_custom_medium_all_reduce_mesh_executor.cc](src/domain/collective_communication/algorithm/impl/coll_executor/coll_all_reduce/coll_custom_medium_all_reduce_mesh_executor.cc) 中编写中等数据量（1M）场景的 AllReduce 算法
4. [coll_custom_huge_all_reduce_mesh_executor.cc](src/domain/collective_communication/algorithm/impl/coll_executor/coll_all_reduce/coll_custom_huge_all_reduce_mesh_executor.cc) 中编写大数据量（1G）场景的 AllReduce 算法

> 【注意】上述代码文件中，选手需要实现的内容已在代码注释中标明

## 5. 编译代码

编译所需的依赖项均已安装，在 HCCL 代码仓执行编译即可：

```bash
cd /home/hccluser/cann-hccl

bash build.sh --nlohmann_path /home/hccluser/nlohmann_json/include
```

## 6. 安装编译结果

编译生成的 HCCL 软件包在 `/home/hccluser/cann-hccl/output` 目录下：

```bash
cd /home/hccluser/cann-hccl/output

./CANN-hccl_alg-8.2.t12.0.b077-linux.aarch64.run
```

安装完成后，用户编译生成的 HCCL 软件包会替换已安装 CANN 开发套件包中的 HCCL 相关软件

## 7. 测试代码

> 【注意】选手可使用评测脚本进行验证：

```bash
cd /home/hccluser/cann-hccl

# 查看使用方法（脚本作用：解析测试工具输出的字符串）
python3 eval.py --help
# 执行算法分析器用例
python3 eval.py --llt
# 执行 HCCLTest 工具用例（3 种数据量的用例各执行 10 次，每次执行间隔 5s）
python3 eval.py --hccltest -n 10 -i 5
```

### 7.1 算法分析器验证

> 【注意】算法分析器能够在无昇腾 NPU 场景下离线测试算法逻辑，包括：死锁检测、资源校验、内存冲突校验等

编译并执行算法分析器用例：

```bash
cd /home/hccluser/cann-hccl

# 编译测试用例，并自动执行
bash build.sh --nlohmann_path /home/hccluser/nlohmann_json/include --test --open_hccl_test

# 手动执行测试用例
export BUILD_TEST_DIR="/home/hccluser/cann-hccl/build/test/"
export LD_LIBRARY_PATH="${BUILD_TEST_DIR}:${LD_LIBRARY_PATH}"
./build/test/open_hccl_test
```

### 7.2 HCCLTest 工具验证

> 【注意】性能测试场景可使用 HCCL Test 工具进行验证，该工具基于真实 NPU 设备进行功能和性能测试

基于 HCCL Test 工具在 NPU 设备上执行验证：

```bash
cd /home/hccluser/Ascend/ascend-toolkit/latest/tools/hccl_test

# 编译 HCCL 性能测试工具
make MPI_HOME=/home/hccluser/mpich ASCEND_DIR=/home/hccluser/Ascend/ascend-toolkit/latest

# 执行 HCCL Test
# 1K
mpirun -np 8 taskset -c 0,2,4,6,8,10,12,14 ./bin/all_reduce_test -b 1k -e 1k -d fp32 -o sum -p 8 -w 100 -n 500
# 1M
mpirun -np 8 taskset -c 0,2,4,6,8,10,12,14 ./bin/all_reduce_test -b 1m -e 1m -d fp32 -o sum -p 8 -w 100 -n 500
# 1G
mpirun -np 8 taskset -c 0,2,4,6,8,10,12,14 ./bin/all_reduce_test -b 1g -e 1g -d fp32 -o sum -p 8 -w 100 -n 500
```

各参数解释如下，详细说明可参考：[昇腾文档中心-HCCL 性能测试工具使用指南][9]

[9]: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha003/devaids/hccltool/HCCLpertest_16_0001.html

```bash
mpirun -np 8 \                          # MPI 进程数量
    taskset -c 0,2,4,6,8,10,12,14 \     # 将 MPI 进程绑定到 0,2,4,6,8,10,12,14 CPU 核（设置 CPU 亲和性，避免操作系统调度干扰，降低波动）
    ./bin/all_reduce_test \             # 可执行文件路径
    -b 1k \                             # 测试数据大小的最小值，单位：Byte
    -e 1k \                             # 测试数据大小的最大值，单位：Byte
    -d fp32 \                           # 测试数据的数据类型
    -o sum \                            # Reduce 操作类型
    -p 8 \                              # NPU 数量
    -w 100 \                            # 预热迭代次数，不计入性能统计
    -n 500                              # 迭代次数
```

> 【注意】赛事工作组评测选手代码时会执行 10 次上述命令，取带宽的均值作为性能得分

### 7.3 使用 Profiling 工具分析程序性能

> 【注意】开启 profiling 后性能会有所下降

1. 生成 profiling 数据

```bash
# 开启 Profiling 开关
export HCCL_TEST_PROFILING=1
export HCCL_TEST_PROFILING_PATH=/home/hccluser/prof

# 执行 HCCLTest 用例
# 会在 /home/hccluser/prof 目录下生成 4 个文件夹，对应每张 NPU 卡
cd /home/hccluser/Ascend/ascend-toolkit/latest/tools/hccl_test
mpirun -np 8 taskset -c 0,2,4,6,8,10,12,14 ./bin/all_reduce_test -b 1k -e 1k -d fp32 -o sum -p 8 -w 100 -n 500

# 导出 Profiling 结果
cd /home/hccluser/prof
msprof --export=on --output=./

# 把每张 NPU 的 Profiling 结果复制到 timeline 目录，包含 8 个 json 文件
mkdir -p timeline
cp -i PROF*/mindstudio_profiler_output/msprof*.json timeline/
```

2. 复制 profiling 结果到本地

在选手本地 PC 终端中使用 `scp` 命令将 profiling 结果复制到本地桌面：

```bash
scp -P PORT hccluser@IP:/home/hccluser/prof/timeline/*.json ~/Desktop
```

3. 使用 Chrome 浏览器打开 profiling 结果

浏览器打开：`chrome://tracing`，将 json 文件拖拽到浏览器中，即可打开

使用方法：通过键盘上的快捷键（w：放大，s：缩小，a：左移，d：右移）进行查看

## 8. 提交代码

执行下列脚本，将选手代码拷贝到 `/result` 目录下

```bash
cd /home/hccluser/cann-hccl

sudo bash submit.sh
```

该脚本将选手编写的定制算法文件拷贝至 `/result` 目录下，用于后续评测：

1. `custom_all_reduce_operator.h`
2. `custom_all_reduce_operator.cc`
3. `coll_custom_small_all_reduce_mesh_executor.h`
4. `coll_custom_small_all_reduce_mesh_executor.cc`
5. `coll_custom_medium_all_reduce_mesh_executor.h`
6. `coll_custom_medium_all_reduce_mesh_executor.cc`
7. `coll_custom_huge_all_reduce_mesh_executor.h`
8. `coll_custom_huge_all_reduce_mesh_executor.cc`

## 9. 结果公布

赛程结束后统一公布成绩

> 【注意】选手开发环境与最终评测环境完全一致

## 10. 调试代码

### 10.1 日志

#### 10.1.1 日志打印

选手可通过调用日志宏保存日志到文件中，便于调试：

```c++
HCCL_DEBUG("[HCCL_CONTEST] Orchestrate start");
HCCL_INFO("[HCCL_CONTEST] Total count: %u", totalCount);
HCCL_WARNING("[HCCL_CONTEST] Cost: %u ms", cost);
```

#### 10.1.2 日志设置

1. 日志级别

HCCL 日志级别默认为 Error，下面通过环境变量设置为 Info 级别：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=1    # 0: debug, 1: info, 2: warn, 3: error
```

2. 日志目录

设置日志存储目录：

```bash
export ASCEND_PROCESS_LOG_PATH=/home/hccluser/log  # 默认为：$HOME/ascend/log
```

设置日志输出到控制台：

```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1
```

3. 日志数量

设置每个进程最多保留的日志数量为较大数字，以防丢失：

```bash
export ASCEND_HOST_LOG_FILE_NUM=1000
```

### 10.2 Core dump 问题

使用 gdb 调试：

> 【注意】编译算法分析器依赖的 HCCL 代码时默认已开启 `-O0 -g` 编译选项

```bash
cd /home/hccluser/cann-hccl

# 基于算法分析器调试 HCCL 定制算法
export BUILD_TEST_DIR="/home/hccluser/cann-hccl/build/test/"
export LD_LIBRARY_PATH="${BUILD_TEST_DIR}:${LD_LIBRARY_PATH}"
gdb --args ./build/test/open_hccl_test
```

### 10.3 Wrong answer 问题

请选手仔细排查定制算法是否符合 AllReduce 算法逻辑
