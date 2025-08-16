set(src_list)
file(GLOB src_list "${CMAKE_CURRENT_SOURCE_DIR}/*.cc")

target_sources(hccl_alg PRIVATE
    ${src_list}
)

add_subdirectory(310P)
