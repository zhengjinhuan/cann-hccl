cmake_minimum_required(VERSION 3.16.0)
project(hccl)

option(BUILD_OPEN_PROJECT "Build open hccl project." ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(BUILD_OPEN_PROJECT)
    include(cmake/config.cmake)
    add_subdirectory(src/domain/collective_communication)

    if(DEFINED ENABLE_TEST)
        add_subdirectory(test)
    endif()

    set(HCCL_HEAD
        inc/hccl/hccl.h
        inc/hccl/hccl_types.h
    )

    install(FILES
        ${HCCL_HEAD}
        DESTINATION ${INSTALL_INCLUDE_DIR}/hccl/ OPTIONAL
    )
endif()
# this is a test commit