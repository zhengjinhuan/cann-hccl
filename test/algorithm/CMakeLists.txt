add_subdirectory(testcase)
add_subdirectory(executor_testcase_generalization)
add_subdirectory(executor_reduce_testcase_generalization)

if(NOT BUILD_OPEN_PROJECT)
run_llt_test(
   TARGET  open_hccl_test
   TASK_NUM 1
)
endif()