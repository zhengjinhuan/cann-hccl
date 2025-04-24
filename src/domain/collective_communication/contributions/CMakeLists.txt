cmake_minimum_required(VERSION 3.16.0)
project(hccl_custom_op)

set(CMAKE_VERBOSE_MAKEFILE ON)

add_library(hccl_custom_op SHARED)

set(src_list
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/custom_allgather.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/mesh/coll_custom_all_gather_mesh_opbase_executor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/mesh/custom_all_gather_mesh_direct.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/custom_all_gather_operator.cc
)

target_sources(hccl_custom_op PRIVATE
    ${src_list}
)

target_include_directories(hccl_custom_op PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/hccl
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/pub_inc
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/base/inc # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/coll_executor # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/legacy # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/base/communicator # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/base/communicator/legacy # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/inc # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/resource_manager # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/task # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/base/alg_template # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/base/alg_template/component/inc # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/health # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/debug/profiling/inc # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/coll_executor/registry # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/operator/registry # 不合理
    ${CMAKE_CURRENT_SOURCE_DIR}/../algorithm/impl/coll_executor/coll_all_gather # 不合理
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/hccl
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/slog/toolchain/
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/metadef/common/util/error_manager/
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/msprof/
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/msprof/toolchain
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/runtime/
)

target_compile_definitions(hccl_custom_op PRIVATE
    OPEN_BUILD_PROJECT
    LOG_CPP)

target_link_directories(hccl_custom_op PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)

target_compile_definitions(hccl_custom_op PRIVATE
    $<$<STREQUAL:${PRODUCT_SIDE},host>:_GLIBCXX_USE_CXX11_ABI=0>
)

target_compile_options(hccl_custom_op PRIVATE
    -Werror
    -fno-common
    -fno-strict-aliasing
    -pipe
    -O3
    -std=c++14
    -fstack-protector-all
)

target_link_options(hccl_custom_op PRIVATE
    -Wl,-z,relro
    -Wl,-z,now
    -Wl,-z,noexecstack
)

target_link_libraries(hccl_custom_op PRIVATE
    -Wl,--no-as-needed
    c_sec
    ascendalog
    -Wl,--no-as-needed
    hccl
    hccl_alg
)

install(TARGETS hccl_custom_op
    LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR} OPTIONAL
)

