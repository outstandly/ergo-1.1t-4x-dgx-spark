cmake_minimum_required(VERSION 3.24)
project(spark_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Target NVIDIA GB10 Blackwell (sm_121) by default; override with -DSPARK_CUDA_ARCH=...
if(NOT DEFINED SPARK_CUDA_ARCH)
    set(SPARK_CUDA_ARCH "121")
endif()
set(CMAKE_CUDA_ARCHITECTURES ${SPARK_CUDA_ARCH})

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Optional libibverbs for direct RoCEv2 RDMA
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
find_library(IBVERBS_LIBRARY ibverbs)
if(IBVERBS_INCLUDE_DIR AND IBVERBS_LIBRARY)
    message(STATUS "Found libibverbs: ${IBVERBS_LIBRARY} (RoCEv2 enabled)")
    set(SPARK_HAVE_ROCE ON)
else()
    message(WARNING "libibverbs not found; building without RoCEv2")
    set(SPARK_HAVE_ROCE OFF)
endif()

add_library(spark_core STATIC
    src/core/config.cpp
    src/core/safetensors.cpp
    src/comm/roce_comm.cu
    src/kernels/ergo_ops.cu
    src/kernels/exl3_mcg.cu
    src/kernels/attention.cu
    src/kernels/dspark_ops.cu
    src/models/ergo_dspark.cu
    src/models/ergo_model.cu
)

target_include_directories(spark_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(spark_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo -Xcompiler=-Wall,-Wno-unused-parameter>
)

target_link_libraries(spark_core PUBLIC
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
)

if(SPARK_HAVE_ROCE)
    target_compile_definitions(spark_core PUBLIC SPARK_HAVE_ROCE=1)
    target_include_directories(spark_core PUBLIC ${IBVERBS_INCLUDE_DIR})
    target_link_libraries(spark_core PUBLIC ${IBVERBS_LIBRARY})
endif()

# Shared C-ABI library for Python/HTTP/Tokenizer frontends
add_library(spark_engine SHARED src/c_api.cpp)
target_link_libraries(spark_engine PRIVATE spark_core)

# Native CLI / benchmark runner
add_executable(spark-cli src/main.cpp)
target_link_libraries(spark-cli PRIVATE spark_core)

# Unit & hardware verification tests
add_executable(test_ergo_ops tests/test_ergo_ops.cu)
target_link_libraries(test_ergo_ops PRIVATE spark_core)

add_executable(test_exl3 tests/test_exl3.cu)
target_link_libraries(test_exl3 PRIVATE spark_core)

add_executable(test_attention tests/test_attention.cu)
target_link_libraries(test_attention PRIVATE spark_core)

add_executable(test_roce tests/test_roce.cu)
target_link_libraries(test_roce PRIVATE spark_core)
