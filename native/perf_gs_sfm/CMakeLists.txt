# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

cmake_minimum_required(VERSION 3.20)
project(perf_gs_sfm_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE NANOBIND_RC
)
if(NOT NANOBIND_RC EQUAL 0)
    message(FATAL_ERROR "Failed to resolve nanobind CMake directory via ${Python_EXECUTABLE}")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
find_package(nanobind CONFIG REQUIRED)

set(EIGEN3_INCLUDE_DIR "" CACHE PATH "Path to Eigen3 include directory")
if(NOT EIGEN3_INCLUDE_DIR)
    find_package(Eigen3 QUIET)
    if(TARGET Eigen3::Eigen)
        get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    else()
        set(_VCPKG_EIGEN "${CMAKE_CURRENT_SOURCE_DIR}/../../outputs/tools/colmap-vcpkg-installed/x64-windows-rel/include/eigen3")
        if(EXISTS "${_VCPKG_EIGEN}/Eigen/Dense")
            set(EIGEN3_INCLUDE_DIR "${_VCPKG_EIGEN}")
        endif()
    endif()
endif()
if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen3 headers not found; pass -DEIGEN3_INCLUDE_DIR=...")
endif()

nanobind_add_module(
    perf_gs_sfm_cpp
    NB_STATIC
    src/module.cpp
)

target_include_directories(perf_gs_sfm_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${EIGEN3_INCLUDE_DIR}"
)

if(MSVC)
    target_compile_options(perf_gs_sfm_cpp PRIVATE /O2 /fp:precise /EHsc /bigobj /utf-8)
else()
    target_compile_options(perf_gs_sfm_cpp PRIVATE -O3 -fPIC)
endif()
