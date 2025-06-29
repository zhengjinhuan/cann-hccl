#include "gtest/gtest.h"

GTEST_API_ int main(int argc, char **argv) {
    // testcase调试代码，只跑特定的用例
    // testing::GTEST_FLAG(filter) = "AllReduceTest.allreduce_910_93_opbase_NHRoneshot";
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
