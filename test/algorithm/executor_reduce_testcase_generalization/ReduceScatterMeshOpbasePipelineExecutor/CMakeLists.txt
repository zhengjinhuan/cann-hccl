target_sources(executor_reduce_hccl_test
    PUBLIC
    test_ReduceScatterMeshOpbasePipelineExecutor.cc
    test_ReduceScatterTypeTest.cc
    test_ReduceScatterHcclAlgoTest.cc
)