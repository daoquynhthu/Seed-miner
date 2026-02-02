#ifndef KERNELS_H
#define KERNELS_H

#include <cuda_runtime.h>
#include <cstdint>

// 常量定义
constexpr int MEM_SIZE = 65536;
constexpr int ADDR_BITS = 16;
constexpr int HIST_SIZE = 16;
constexpr int PAGE_BITMAP_SIZE = 8; // 256 bits / 32

// VM 核心 Kernel
__global__ void vm_step_kernel(
    uint8_t** mem_ptrs,
    int32_t* pcs,
    int64_t* step_counts,
    uint8_t* stuck_flags,
    int32_t* pc_histories,
    int64_t* flip_counts,
    uint32_t* active_pages,
    int num_instances,
    int steps_to_run
);

// 重置 Kernel
__global__ void reset_instances_kernel(
    const int32_t* indices,
    int num_indices,
    int32_t* pcs,
    int64_t* step_counts,
    uint8_t* stuck_flags,
    int64_t* flip_counts,
    int64_t* saved_milestones,
    int32_t* pc_histories,
    uint32_t* active_pages,
    uint64_t* seeds,
    const uint64_t* new_seed_values
);

// 扫描候选者 Kernel (Atomic IO Optimization)
__global__ void scan_candidates_kernel(
    const int64_t* step_counts,
    const uint8_t* stuck_flags,
    const int64_t* saved_milestones,
    const uint64_t* seed_offsets,
    int num_instances,
    int* d_reset_count,
    int32_t* d_reset_indices,
    int* d_save_count,
    int32_t* d_save_indices,
    int* d_save_offsets_indices,
    unsigned long long* d_max_steps
);

__global__ void save_milestones_kernel(
    const int32_t* indices,
    int num_indices,
    const int64_t* step_counts,
    int64_t* saved_milestones
);

__global__ void generate_seeds_kernel(
    uint8_t** mem_ptrs,
    const int32_t* indices,
    const uint64_t* base_state,
    uint64_t* seeds_out,
    int count
);

void upload_weyl_inc(const uint64_t* host_inc);

#endif
