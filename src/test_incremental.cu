#include "miner.h"
#include "kernels.h"
#include <cuda_runtime.h>
#include <cassert>
#include <vector>
#include <cstdint>
#include <cstring>

int main() {
    const int num_instances = 2;
    const int steps_per_batch = 128;
    const size_t mem_bytes = static_cast<size_t>(num_instances) * MEM_SIZE;

    std::vector<uint8_t> host_mems(mem_bytes);
    for (int i = 0; i < num_instances; ++i) {
        std::vector<uint8_t> temp;
        Miner::GenerateSeedMemory(100 + i, MEM_SIZE, temp);
        std::memcpy(host_mems.data() + static_cast<size_t>(i) * MEM_SIZE, temp.data(), MEM_SIZE);
    }

    uint8_t* d_mems = nullptr;
    int32_t* d_pcs = nullptr;
    int64_t* d_step_counts = nullptr;
    uint8_t* d_stuck_flags = nullptr;
    int32_t* d_pc_histories = nullptr;
    int64_t* d_flip_counts = nullptr;
    uint32_t* d_active_pages = nullptr;

    assert(cudaMalloc(&d_mems, mem_bytes) == cudaSuccess);
    assert(cudaMalloc(&d_pcs, num_instances * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_step_counts, num_instances * sizeof(int64_t)) == cudaSuccess);
    assert(cudaMalloc(&d_stuck_flags, num_instances * sizeof(uint8_t)) == cudaSuccess);
    assert(cudaMalloc(&d_pc_histories, num_instances * HIST_SIZE * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_flip_counts, num_instances * sizeof(int64_t)) == cudaSuccess);
    assert(cudaMalloc(&d_active_pages, num_instances * PAGE_BITMAP_SIZE * sizeof(uint32_t)) == cudaSuccess);

    assert(cudaMemcpy(d_mems, host_mems.data(), mem_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemset(d_pcs, 0, num_instances * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMemset(d_step_counts, 0, num_instances * sizeof(int64_t)) == cudaSuccess);
    assert(cudaMemset(d_stuck_flags, 0, num_instances * sizeof(uint8_t)) == cudaSuccess);
    assert(cudaMemset(d_pc_histories, 0, num_instances * HIST_SIZE * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMemset(d_flip_counts, 0, num_instances * sizeof(int64_t)) == cudaSuccess);
    assert(cudaMemset(d_active_pages, 0, num_instances * PAGE_BITMAP_SIZE * sizeof(uint32_t)) == cudaSuccess);

    int threads = 256;
    int blocks = 1;

    vm_step_kernel<<<blocks, threads>>>(
        d_mems, d_pcs, d_step_counts, d_stuck_flags,
        d_pc_histories, d_flip_counts, d_active_pages,
        num_instances, steps_per_batch
    );
    assert(cudaDeviceSynchronize() == cudaSuccess);

    vm_step_kernel<<<blocks, threads>>>(
        d_mems, d_pcs, d_step_counts, d_stuck_flags,
        d_pc_histories, d_flip_counts, d_active_pages,
        num_instances, steps_per_batch
    );
    assert(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint8_t> out_mem(MEM_SIZE);
    std::vector<int32_t> pcs(num_instances);
    std::vector<int64_t> step_counts(num_instances);

    assert(cudaMemcpy(out_mem.data(), d_mems, MEM_SIZE, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(pcs.data(), d_pcs, num_instances * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(step_counts.data(), d_step_counts, num_instances * sizeof(int64_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    std::vector<uint8_t> cpu_mem;
    Miner::GenerateSeedMemory(100, MEM_SIZE, cpu_mem);
    int32_t pc = 0;
    int64_t steps = 0;
    Miner::RunCpuVm(cpu_mem, pc, steps, steps_per_batch * 2);

    assert(steps == steps_per_batch * 2);
    assert(step_counts[0] == steps);
    assert(pcs[0] == pc);
    assert(cpu_mem == out_mem);

    cudaFree(d_mems);
    cudaFree(d_pcs);
    cudaFree(d_step_counts);
    cudaFree(d_stuck_flags);
    cudaFree(d_pc_histories);
    cudaFree(d_flip_counts);
    cudaFree(d_active_pages);

    return 0;
}
