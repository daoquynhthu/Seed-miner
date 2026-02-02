cmake_minimum_required(VERSION 3.18)
project(ChaoticVMMiner LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# 设置 CUDA 架构 (根据用户可能的显卡调整，5060 属于 Ada Lovelace sm_89)
# 如果不确定，可以设置 auto 或者常用架构列表
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native") 
endif()

# 包含目录
include_directories(src)

# 查找依赖 (LMDB 需要单独安装，这里假设已有或后续添加，暂时只做核心计算部分)
# find_package(LMDB REQUIRED) 

# 源文件列表
set(SOURCES
    src/main.cpp
    src/miner.cu
    src/sha512.cpp
    src/kernels.cu
)

# 可执行文件
add_executable(cuda_miner ${SOURCES})

# 链接库 (根据需要链接 CUDA 库)
target_link_libraries(cuda_miner PRIVATE cuda cudart)

# enable_testing()
# 
# add_executable(test_unit
#     src/test_unit.cu
#     src/miner.cu
#     src/sha512.cpp
#     src/kernels.cu
# )
# target_link_libraries(test_unit PRIVATE cuda cudart)
# add_test(NAME unit COMMAND test_unit)
# 
# add_executable(test_incremental
#     src/test_incremental.cu
#     src/miner.cu
#     src/sha512.cpp
#     src/kernels.cu
# )
# target_link_libraries(test_incremental PRIVATE cuda cudart)
# add_test(NAME incremental COMMAND test_incremental)

# 编译选项优化
if(MSVC)
    # 移除 /Oi /Ot，因为这些是 MSVC 的优化选项，通过 -Xcompiler 传递可能会有冲突或重复
    # CMake 的 Release 模式已经包含了 /O2
    # target_compile_options(cuda_miner PRIVATE /O2 /Oi /Ot)
    
    # 正确传递 MSVC 选项给 Host 编译器
    target_compile_options(cuda_miner PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /Oi /Ot>)
    
    # 对于 CUDA，使用 -Xcompiler 将选项传给 MSVC
    target_compile_options(cuda_miner PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>)
else()
    target_compile_options(cuda_miner PRIVATE -O3 -march=native)
endif()
