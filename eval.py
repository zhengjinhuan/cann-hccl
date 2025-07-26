import argparse
import subprocess
import csv
import time
import math
import os
import logging
import re

from typing import List, Optional, Union, Dict, Tuple


# 日志
logger = logging.getLogger("hccl_eval_logger")
logger.setLevel(logging.DEBUG)
# 日志文件打印
file_fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler = logging.FileHandler("hccl_contest_eval.log")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(file_fmt)
# 控制台打印
console_fmt = logging.Formatter("%(message)s")
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(console_fmt)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

cmd_t = Union[List[str], str]

ascend_home_path: str = os.getenv("ASCEND_HOME_PATH", default="")


def exec(
    cmd: cmd_t,
    /,
    pwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str]:
    """执行命令并获取输出"""
    result = subprocess.run(
        cmd,
        cwd=pwd,
        env=env,
        shell=True,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.returncode, result.stdout, result.stderr


class HcclTestResult:
    data_size: int = 0  # 数据大小(Bytes)
    aveg_time: float = 0.0  # 平均时间(us)
    alg_bandwidth: float = 0.0  # 算法带宽(GB/s)
    check_result: str = "failed"  # 检查结果

    @property
    def headers(self) -> List[str]:
        return [
            "data_size(Bytes)",
            "aveg_time(us)",
            "alg_bandwidth(GB/s)",
            "check_result",
        ]

    def __str__(self):
        return f"alg_bandwidth: {self.alg_bandwidth}, check_result: {self.check_result}"

    @classmethod
    def parse(cls, output: str):
        """
        解析 HCCLTest 输出结果

        结果正确输出样例：

        $ mpirun -np 4 taskset -c 0,2,4,6 ./bin/all_reduce_test -b 512k -e 512k -d fp32 -o sum -p 4 -w 100 -n 500
        the minbytes is 524288, maxbytes is 524288, iters is 500, warmup_iters is 100
        data_size(Bytes): | aveg_time(us): | alg_bandwidth(GB/s): | check_result:
        524288            | 102.29         | 5.12530              | success

        结果错误输出样例：

        $ mpirun -np 4 taskset -c 0,2,4,6 ./bin/all_reduce_test -b 64m -e 64m -d fp32 -o sum -p 4 -w 100 -n 500
        the minbytes is 67108864, maxbytes is 67108864, iters is 500, warmup_iters is 100
        check buf[14783552] error, exp:8.000000, act:6.000000
        total err is 192
        rank id 0, check result failed, 67108864          | 3665.90        | 18.30623             | failed
        data_size(Bytes): | aveg_time(us): | alg_bandwidth(GB/s): | check_result:
        67108864          | 3665.90        | 18.30623             | failed
        """

        headers = [
            "data_size(Bytes)",
            "aveg_time(us)",
            "alg_bandwidth(GB/s)",
            "check_result",
        ]

        lines = output.splitlines()
        test_rst = HcclTestResult()

        def parse_line(line: str) -> HcclTestResult:
            parts = [p.strip() for p in line.split("|")]
            try:
                rst = HcclTestResult()
                rst.data_size = int(parts[0])
                rst.aveg_time = float(parts[1])
                rst.alg_bandwidth = float(parts[2])
                rst.check_result = parts[3]
            except (ValueError, IndexError) as e:
                logger.error("Failed to parse: %s", line)
                logger.exception("Error: %s", e)
                raise e
            return rst

        for idx, line in enumerate(lines):
            # 标题行
            if all(header in line for header in headers):
                # 解析标题行的下一行
                assert idx < len(line)
                test_rst = parse_line(lines[idx + 1])

            # 结果错误，带宽设为 0，不得分
            failed_pos = line.find("check result failed")
            if failed_pos >= 0:
                logger.debug("Check result failed")
                # 解析错误行结果
                last_comma_pos = line.find(",", failed_pos)
                test_rst = parse_line(line[last_comma_pos + 1 :])
                test_rst.alg_bandwidth = 0.0
                return test_rst

        return test_rst


def eval_hccl_test(
    *,
    npus: int = 4,
    iters: int = 10,
    interval: int = 5,
):
    """
    评测 HCCLTest

    分别执行 3 种数据量 10 次，取带宽均值：
    mpirun -np 4 taskset -c 0,2,4,6 ./bin/all_reduce_test -b 512k -e 512k -d fp32 -o sum -p 4 -w 100 -n 500
    mpirun -np 4 taskset -c 0,2,4,6 ./bin/all_reduce_test -b 2m -e 2m -d fp32 -o sum -p 4 -w 100 -n 500
    mpirun -np 4 taskset -c 0,2,4,6 ./bin/all_reduce_test -b 64m -e 64m -d fp32 -o sum -p 4 -w 100 -n 500
    """

    data_sizes = ["512k", "2m", "64m"]
    pwd = os.path.join(ascend_home_path, "tools", "hccl_test")

    # 3 种数据量
    for size in data_sizes:
        cores = ",".join(str(2 * i) for i in range(npus))
        cmd = f"mpirun -np {npus} taskset -c {cores} ./bin/all_reduce_test -b {size} -e {size} -d fp32 -o sum -p {npus} -w 100 -n 500"

        # 跑 10 次测试
        results: List[HcclTestResult] = []
        for i in range(iters):
            logger.debug("[%s][%d/%d] Evaluating with cmd: %s", size, i + 1, iters, cmd)
            # 执行命令
            _, output, _ = exec(cmd, pwd=pwd)
            logger.debug("[%s][%d/%d] Output:\n%s", size, i + 1, iters, output)
            # 解析输出
            rst = HcclTestResult.parse(output)
            results.append(rst)
            logger.info("[%s][%d/%d] %s", size, i + 1, iters, rst)

            if i < iters - 1 and interval > 0:
                time.sleep(interval)

        total_bw = math.fsum(rst.alg_bandwidth for rst in results)
        aveg_bw = total_bw / iters
        logger.warning("Data size: %s, average bandwidth: %f(GB/s)", size, aveg_bw)


def eval_gtest():
    """
    评测算法分析器用例，执行 5 种数据量、3 种数据类型共 15 个用例

    正确结果样例：

    [----------] 15 tests from AllReduceTest (503 ms total)

    [----------] Global test environment tear-down
    [==========] 15 tests from 1 test suite ran. (503 ms total)
    [  PASSED  ] 15 tests.

    错误结果样例：

    [----------] 15 tests from AllReduceTest (233 ms total)

    [----------] Global test environment tear-down
    [==========] 15 tests from 1 test suite ran. (234 ms total)
    [  PASSED  ] 14 tests.
    [  FAILED  ] 1 tests, listed below:
    [  FAILED  ] AllReduceTest.allreduce_contest_test_910b_512k_int8

    1 FAILED TESTS
    """
    ld_library_path = os.getenv("LD_LIBRARY_PATH", "")
    build_test_path = f"/home/hccluser/cann-hccl/build/test"
    env = None
    if build_test_path not in ld_library_path:
        env = {"LD_LIBRARY_PATH": f"{build_test_path}:{ld_library_path}"}

    cmd = "./open_hccl_test"
    logger.debug("Evaluating with cmd: %s", cmd)
    _, output, _ = exec(cmd, env=env, pwd=build_test_path)
    logger.debug("Output:\n%s", output)

    # 通过数量
    passed_match = re.search(r"\[  PASSED  \] (\d+) tests?\.", output)
    passed_count = int(passed_match.group(1)) if passed_match else 0

    # 失败数量
    failed_match = re.search(r"\[  FAILED  \] (\d+) tests?", output)
    failed_count = int(failed_match.group(1)) if failed_match else 0

    # 失败用例列表
    failed_tests = []
    if failed_count > 0:
        failed_tests = set(re.findall(r"\[  FAILED  \] (\w+\.\w+)", output))

    logger.info("[  PASSED  ] %d tests.", passed_count)
    if failed_count > 0:
        logger.info("[  FAILED  ] %d tests, listed below:", failed_count)
    for failed_test in failed_tests:
        logger.info("[  FAILED  ] %s", failed_test)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation tool")
    parser.add_argument("--llt", action="store_true", help="LLT tests")
    parser.add_argument("--hccltest", action="store_true", help="HCCLTest tests")
    parser.add_argument("-p", "--npus", type=int, default=4, help="HCCLTest tests - NPU count")
    parser.add_argument("-n", "--iters", type=int, default=10, help="HCCLTest tests - iterations")
    parser.add_argument("-i", "--interval", type=int, default=5, help="HCCLTest tests - interval")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.hccltest:
        logger.info("Evaluating by HcclTest")
        eval_hccl_test(
            npus=args.npus,
            iters=args.iters,
            interval=args.interval,
        )

    if args.llt:
        logger.info("Evaluating LLT tests")
        eval_gtest()


if __name__ == "__main__":
    main()
