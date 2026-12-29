cmake_minimum_required(VERSION 3.22)

set(CMAKE_CUDA_ARCHITECTURES "86;89" CACHE STRING "Any subset of 86 and 89")
set(BSA3D_OPT_LEVEL "2" CACHE STRING "0 to 3")
if(NOT BSA3D_OPT_LEVEL MATCHES "^[0-3]$")
  message(FATAL_ERROR "BSA3D_OPT_LEVEL must be 0 to 3")
endif()
set(CMAKE_BUILD_TYPE "" CACHE STRING "Empty: only BSA3D_OPT_LEVEL applies")

project(bsa3d_v4 LANGUAGES CXX CUDA)

# 86, 89 or 8689
string(REPLACE ";" "" ARCH "${CMAKE_CUDA_ARCHITECTURES}")

add_library(bsa3d_v4 SHARED src/bsa3d_v4_cuda.cu)
target_include_directories(bsa3d_v4 PUBLIC include)
target_compile_features(bsa3d_v4 PRIVATE cuda_std_17)
target_compile_definitions(bsa3d_v4 PRIVATE BSA_V4_TARGET_ARCH=${ARCH})
target_compile_options(bsa3d_v4 PRIVATE -O${BSA3D_OPT_LEVEL})
set_target_properties(bsa3d_v4 PROPERTIES CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
