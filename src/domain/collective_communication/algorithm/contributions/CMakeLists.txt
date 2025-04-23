set(src_list
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/custom_allgather.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/mesh/coll_custom_all_gather_mesh_opbase_executor.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/mesh/custom_all_gather_mesh_direct.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/custom_allgather/custom_all_gather_operator.cc
)

target_sources(hccl_alg PRIVATE
    ${src_list}
)
