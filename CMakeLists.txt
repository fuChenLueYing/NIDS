cmake_minimum_required(VERSION 3.24)
if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded")
endif()
project(ModernNIDS
    VERSION 2.1.1
    DESCRIPTION "NIDS C++20 Core Engine (AFCM++ & 76-Dim Causal Zeek Stream Aggregator)"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NIDS_BUILD_TESTS "Build C++20 unit tests" ON)
option(NIDS_ENABLE_OPENMP "Enable OpenMP multi-threading acceleration" ON)

if(NIDS_ENABLE_OPENMP)
    find_package(OpenMP)
endif()

# -----------------------------------------------------------------------------
# 核心静态库: nids_core_lib (AFCM++ 核模糊聚类 + Zeek O(1) 滑动窗口流特征聚合)
# -----------------------------------------------------------------------------
add_library(nids_core_lib STATIC
    cpp/src/afcm.cpp
    cpp/src/feature_aggregator.cpp
    cpp/src/json_reader.cpp
)

target_include_directories(nids_core_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)

if(MSVC)
    target_compile_options(nids_core_lib PRIVATE
        /W4 /utf-8 /permissive-
        $<$<CONFIG:Release>:/O2 /Oi /GL>
    )
    target_link_options(nids_core_lib PUBLIC
        $<$<CONFIG:Release>:/LTCG>
    )
else()
    target_compile_options(nids_core_lib PRIVATE
        -Wall -Wextra -Wpedantic
        $<$<CONFIG:Release>:-O3>
    )
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(nids_core_lib PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(nids_core_lib PUBLIC NIDS_HAS_OPENMP=1)
endif()

# -----------------------------------------------------------------------------
# 命令行可执行程序: nids-core
# -----------------------------------------------------------------------------
add_executable(nids-core cpp/src/main.cpp)
target_link_libraries(nids-core PRIVATE nids_core_lib)

if(MSVC)
    target_compile_options(nids-core PRIVATE /W4 /utf-8 /permissive-)
endif()

install(TARGETS nids-core RUNTIME DESTINATION bin)

# -----------------------------------------------------------------------------
# CTest 单元测试
# -----------------------------------------------------------------------------
if(NIDS_BUILD_TESTS)
    enable_testing()
    add_executable(test_nids_core cpp/tests/test_nids_core.cpp)
    target_link_libraries(test_nids_core PRIVATE nids_core_lib)
    if(MSVC)
        target_compile_options(test_nids_core PRIVATE /W4 /utf-8 /permissive-)
    endif()
    add_test(NAME NidsCoreUnitTests COMMAND test_nids_core)
endif()
