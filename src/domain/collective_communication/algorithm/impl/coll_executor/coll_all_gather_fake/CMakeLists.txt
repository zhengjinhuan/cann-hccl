set(src_list
  ${CMAKE_CURRENT_SOURCE_DIR}/coll_all_gather_fake_executor.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/coll_all_gather_fake_mesh_executor.cc
)

target_sources(hccl_alg PRIVATE
  ${src_list}
)