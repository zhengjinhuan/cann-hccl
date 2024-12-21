set(src_list_pub
    ${CMAKE_CURRENT_SOURCE_DIR}/reduce_ring.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/reduce_recursive_hd.cc
)

target_sources(hccl_alg PRIVATE
    ${src_list_pub}
)
