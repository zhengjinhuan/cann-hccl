set(src_list_pub
    ${CMAKE_CURRENT_SOURCE_DIR}/all_gather_fake_mesh_aicpu.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/all_gather_fake_ring_aicpu.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/all_gather_fake_ring_aicpu_async.cc
)

target_sources(hccl_alg PRIVATE
    ${src_list_pub}
)