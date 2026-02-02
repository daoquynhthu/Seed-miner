#include "kernels.h"
#include <cstdio>

// Constant memory for Weyl increment (64KB)
__constant__ uint64_t c_weyl_inc[8192];

void upload_weyl_inc(const uint64_t* host_inc) {
    cudaMemcpyToSymbol(c_weyl_inc, host_inc, 8192 * sizeof(uint64_t));
}

// Device helper: read 16-bit address
__device__ __forceinline__ uint16_t read_addr_gpu(const uint8_t* mem, int start) {
    int offset = start & 0xFFFF;
    uint16_t val = 0;
    
    // Fast path: No wrap-around
    if (offset <= 65520) {
        // Optimization: Aligned reads with funnel shift reconstruction
        // This avoids "misaligned address" errors on strict architectures/settings
        
        uint64_t aligned_offset = offset & ~7;
        int rem = offset & 7;
        const uint64_t* ptr = (const uint64_t*)(mem + aligned_offset);
        
        uint64_t w0 = __ldg(ptr);
        uint64_t w1 = __ldg(ptr + 1);
        uint64_t w2 = 0;
        
        // Read w2 only if needed (rem > 0) to avoid OOB reads
        if (rem > 0) {
            w2 = __ldg(ptr + 2);
        }
        
        uint64_t v0, v1;
        if (rem == 0) {
            v0 = w0;
            v1 = w1;
        } else {
            // Little Endian Funnel Shift
            // We want bytes [rem .. rem+7] from w0/w1 pair
            // w0 >> (rem*8) gives lower part
            // w1 << ((8-rem)*8) gives upper part
            int shift_right = rem * 8;
            int shift_left = (8 - rem) * 8;
            v0 = (w0 >> shift_right) | (w1 << shift_left);
            v1 = (w1 >> shift_right) | (w2 << shift_left);
        }
        
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            val = (val << 1) | ((v0 >> (i * 8)) & 0xFF);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            val = (val << 1) | ((v1 >> (i * 8)) & 0xFF);
        }
    } else {
        // Fallback: Wrap-around case
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            val = (val << 1) | __ldg(&mem[(offset + i) & 0xFFFF]);
        }
    }
    return val;
}

__global__ void scan_candidates_kernel(
    const int64_t* step_counts,
    const uint8_t* stuck_flags,
    const int64_t* saved_milestones,
    const uint64_t* seed_offsets,
    const uint32_t* active_pages,
    const int64_t* flip_counts,
    int num_instances,
    int* d_reset_count,
    int32_t* d_reset_indices,
    int* d_save_count,
    int32_t* d_save_indices,
    int32_t* d_save_active_counts,
    int64_t* d_save_flip_counts,
    unsigned long long* d_max_steps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_instances) return;

    int64_t steps = step_counts[idx];
    if (d_max_steps) {
        atomicMax(d_max_steps, (unsigned long long)steps);
    }
    bool is_stuck = stuck_flags[idx];
    int64_t last_saved = saved_milestones[idx];

    bool need_reset = false;

    if (is_stuck) {
        need_reset = true;
    } else if (steps >= 1000000) { // L1 Threshold: 1M
        // Complexity Check
        int active_page_count = 0;
        #pragma unroll
        for(int k=0; k<8; ++k) {
             active_page_count += __popc(active_pages[(int64_t)idx * 8 + k]);
        }
        
        int64_t flips = flip_counts[idx];
        
        // Strict Quality Criteria:
        // 1. Touched > 2 pages (512 bytes)
        // 2. Performed significant writes (flips > 1000)
        if (active_page_count > 2 && flips > 1000) {
            // Save only if not already saved
            if (last_saved < 1000000) {
                 int pos = atomicAdd(d_save_count, 1);
                 d_save_indices[pos] = idx;
                 d_save_active_counts[pos] = active_page_count;
                 d_save_flip_counts[pos] = flips;
            }
        }
        
        // Save-and-Kill: Always reset after reaching 1M to maximize efficiency
        need_reset = true;
    }

    if (need_reset) {
        int pos = atomicAdd(d_reset_count, 1);
        d_reset_indices[pos] = idx;
    }
}

__global__ void generate_seeds_kernel(
    uint8_t** mem_ptrs,
    const int32_t* indices,
    const uint64_t* base_state,
    uint64_t* seeds_out,
    int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    int idx = indices[i];
    uint8_t* my_mem = mem_ptrs[idx];
    uint64_t hash = 1469598103934665603ULL;
    uint64_t carry = 0;

    // 65536 bytes = 8192 words
    for (int k = 0; k < 8192; ++k) {
        uint64_t inc = c_weyl_inc[k];
        
        // 128-bit mul: p = inc * i (where i is offset from base)
        unsigned long long p_lo = inc * i;
        unsigned long long p_hi = __umul64hi(inc, i);
        
        uint64_t b = base_state[k];
        uint64_t sum1 = b + p_lo;
        uint64_t c1 = (sum1 < b);
        
        uint64_t sum2 = sum1 + carry;
        uint64_t c2 = (sum2 < sum1);
        
        uint64_t val = sum2;
        carry = p_hi + c1 + c2;
        
        // Write to memory
        ((uint64_t*)my_mem)[k] = val;
        
        // FNV-1a Hash (unrolled 8 bytes)
        #pragma unroll
        for(int j=0; j<8; ++j) {
            uint8_t byte = (val >> (j*8)) & 0xFF;
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
    }
    
    seeds_out[idx] = hash;
}

__global__ void vm_step_kernel(
    uint8_t** mem_ptrs,
    int32_t* pcs,
    int64_t* step_counts,
    uint8_t* stuck_flags,
    int64_t* pc_histories,
    int64_t* flip_counts,
    uint32_t* active_pages,
    int num_instances,
    int steps_to_run
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_instances) return;
    if (stuck_flags[idx]) return;

    // Register caching for state
    int32_t pc = pcs[idx];
    int64_t step_count = step_counts[idx];
    int64_t flip_count = flip_counts[idx];
    uint8_t* my_mem = mem_ptrs[idx];
    
    // Improved Stuck Detection (Hybrid Teleporting Snapshot)
    // Uses 4 slots in pc_histories:
    // [0]: Long-term Snapshot PC (Brent's Algorithm, Power-of-2)
    // [1]: Long-term Snapshot FlipCount
    // [2]: Short-term Snapshot PC (Rolling 128-step window)
    // [3]: Short-term Snapshot FlipCount
    
    int32_t long_pc = (int32_t)pc_histories[(int64_t)idx * HIST_SIZE + 0];
    int64_t long_flip = pc_histories[(int64_t)idx * HIST_SIZE + 1];
    int32_t short_pc = (int32_t)pc_histories[(int64_t)idx * HIST_SIZE + 2];
    int64_t short_flip = pc_histories[(int64_t)idx * HIST_SIZE + 3];

    // A2 Optimization: Register Buffering for Active Pages
    // 65536 bytes / 256 bytes per page = 256 bits = 8 x 32-bit words
    // Accumulate changes locally to avoid global atomic contention
    uint32_t local_active_pages[8] = {0};

    for (int s = 0; s < steps_to_run; ++s) {
        uint8_t opcode = my_mem[pc];
        int modified_addr = -1;

        if (opcode == 0) { // FLIP_AND_JUMP
            uint16_t p = read_addr_gpu(my_mem, pc + 1);
            uint16_t a = read_addr_gpu(my_mem, pc + 1 + 16);
            uint16_t b = read_addr_gpu(my_mem, pc + 1 + 32);

            uint8_t old_val = my_mem[p];
            my_mem[p] = 1 - old_val;
            pc = (old_val == 0) ? a : b;
            flip_count++;
            modified_addr = p;
        } else { // COPY_AND_JUMP
            uint16_t s_addr = read_addr_gpu(my_mem, pc + 1);
            uint16_t d_addr = read_addr_gpu(my_mem, pc + 1 + 16);
            uint16_t a = read_addr_gpu(my_mem, pc + 1 + 32);
            uint16_t b = read_addr_gpu(my_mem, pc + 1 + 48);

            my_mem[d_addr] = my_mem[s_addr];
            pc = (my_mem[d_addr] == 0) ? a : b;
            modified_addr = d_addr;
        }

        // Active page recording (Local Buffer)
        if (modified_addr != -1) {
            int page_idx = modified_addr >> 8; // div 256
            int word_idx = page_idx >> 5;      // div 32
            int bit_in_word = page_idx & 31;   // mod 32
            local_active_pages[word_idx] |= (1u << bit_in_word);
        }

        step_count++;
        
        // Hybrid Stuck Detection Strategy
        // 1. Long-term: Brent's Algorithm (Power-of-2 interval)
        //    Catches ANY loop eventually.
        // 2. Short-term: Fixed 128-step rolling window
        //    Catches small, tight loops immediately (eliminates "sampling blind spots").

        bool update_long = ((step_count & (step_count - 1)) == 0); // Power of 2
        bool update_short = ((step_count & 63) == 0);              // Every 64 steps

        if (update_long) {
            long_pc = pc;
            long_flip = flip_count;
        } else {
            // Strict check: If PC matches long-term snapshot, we consider it a loop.
            // This catches "flip traps" where flip_count increases but PC loops.
            if (pc == long_pc) {
                stuck_flags[idx] = 1;
                break;
            }
        }

        if (idx == 571 && step_count < 200) {
             // printf("Idx:571 Step:%lld PC:%d ShortPC:%d Update:%d\n", step_count, pc, short_pc, (int)update_short);
        }

        if (update_short) {
            short_pc = pc;
            short_flip = flip_count;
        } else {
            // Short-term: Require EXACT match (PC and Flip) to avoid killing valid tight loops
            if (pc == short_pc && flip_count == short_flip) {
                stuck_flags[idx] = 1;
                break;
            }
        }
    }

    // Flush local active pages to global memory
    #pragma unroll
    for(int i=0; i<8; ++i) {
        if (local_active_pages[i] != 0) {
            atomicOr(&active_pages[(int64_t)idx * PAGE_BITMAP_SIZE + i], local_active_pages[i]);
        }
    }

    // Write back state
    pcs[idx] = pc;
    step_counts[idx] = step_count;
    flip_counts[idx] = flip_count;
    
    // Write back history snapshots
    pc_histories[(int64_t)idx * HIST_SIZE + 0] = long_pc;
    pc_histories[(int64_t)idx * HIST_SIZE + 1] = long_flip;
    pc_histories[(int64_t)idx * HIST_SIZE + 2] = short_pc;
    pc_histories[(int64_t)idx * HIST_SIZE + 3] = short_flip;
}

__global__ void save_milestones_kernel(
    const int32_t* indices,
    int num_indices,
    const int64_t* step_counts,
    int64_t* saved_milestones
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_indices) return;

    int idx = indices[i];
    saved_milestones[idx] = step_counts[idx];
}

__global__ void reset_instances_kernel(
    const int32_t* indices,
    int num_indices,
    int32_t* pcs,
    int64_t* step_counts,
    uint8_t* stuck_flags,
    int64_t* flip_counts,
    int64_t* saved_milestones,
    int64_t* pc_histories,
    uint32_t* active_pages,
    uint64_t* seeds,
    const uint64_t* new_seed_values
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_indices) return;

    int idx = indices[i];
    pcs[idx] = 0;
    step_counts[idx] = 0;
    stuck_flags[idx] = 0;
    flip_counts[idx] = 0;
    saved_milestones[idx] = 0;

    for (int j = 0; j < HIST_SIZE; ++j) {
        pc_histories[(int64_t)idx * HIST_SIZE + j] = 0;
    }
    for (int j = 0; j < PAGE_BITMAP_SIZE; ++j) {
        active_pages[(int64_t)idx * PAGE_BITMAP_SIZE + j] = 0;
    }
    if (seeds && new_seed_values) {
        seeds[idx] = new_seed_values[i];
    }
}
