#include "miner.h"
#include "kernels.h"
#include "sha512.h"
#include <iostream>
#include <random>
#include <chrono>
#include <iomanip>

#include <fstream>
#include <cstring>
#include <filesystem> // For absolute paths
#include <intrin.h>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}



static uint64_t hash_seed_memory(const uint8_t* mem, int mem_size) {
    uint64_t hash = 1469598103934665603ULL;
    for (int i = 0; i < mem_size; ++i) {
        hash ^= static_cast<uint64_t>(mem[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}




// count_bits_u32 removed to fix warning
// static int count_bits_u32(uint32_t value) { ... }

Miner::Miner(int num_instances, int mem_size, int steps_per_batch) 
    : num_instances_(num_instances), mem_size_(mem_size), running_(false), steps_per_batch_(steps_per_batch),
      d_mem_ptrs_(nullptr), d_pcs_(nullptr), d_step_counts_(nullptr),
      d_stuck_flags_(nullptr), d_pc_histories_(nullptr), d_flip_counts_(nullptr),
      d_active_pages_(nullptr), d_saved_milestones_(nullptr),
      d_seeds_(nullptr), d_new_seed_values_(nullptr), reset_batch_limit_(1000), has_checkpoint_seeds_(false),
      db_("solutions.bin")
{
    state_.gpu_offset = 0;
    state_.total_seeds_saved = 0;
    state_.total_processed_steps = 0;
    state_.total_eliminated_seeds = 0;
    state_.cumulative_time_sec = 0.0;
    state_.count_L1 = 0;
    state_.count_L2 = 0;
    state_.count_L3 = 0;
    state_.max_steps_history = 0;
    
    // DEBUG: Force start offset to problematic range
    // state_.gpu_offset = 65536; 

    if (steps_per_batch_ < 1) {
        steps_per_batch_ = 1;
    }
    // seed_counter_.assign(mem_size_, 0); // Removed
    std::memset(weyl_initial_state_, 0, sizeof(weyl_initial_state_));
    std::memset(weyl_inc_, 0, sizeof(weyl_inc_));
    
    // Check for existing checkpoint
    if (std::filesystem::exists(checkpoint_file_)) {
        load_checkpoint();
    }
    
    // Check if Weyl state loaded (simple check: increment must be odd)
    if ((weyl_inc_[0] & 1) == 0) {
        init_weyl_state();
    }
    
    h_stuck_flags_.resize(num_instances);
    h_pcs_.resize(num_instances);
    h_step_counts_.resize(num_instances);
    h_flip_counts_.resize(num_instances);
    h_saved_milestones_.resize(num_instances, 0);
    // new_seeds_buffer_.resize((size_t)num_instances * mem_size); // Removed
    temp_seeds_buffer_.resize((size_t)reset_batch_limit_ * mem_size);
    h_seeds_.resize(num_instances);
    h_seed_offsets_.resize(num_instances);
    // h_seed_mems_.resize((size_t)num_instances * mem_size); // Removed
    h_new_seed_values_.resize(reset_batch_limit_);
    indices_to_reset_.reserve(num_instances);
    
    // validation_running_ = true; // 4 threads should be sufficient for validation without starving the GPU driver.
    /*
    int num_threads = 4;
    std::cout << "Starting " << num_threads << " validation threads..." << std::endl;
    for(int i=0; i<num_threads; ++i) {
        validator_threads_.emplace_back(&Miner::process_validation_queue, this);
    }
    */
    
    // Start IO thread
    io_running_ = true;
    io_thread_ = std::thread(&Miner::io_loop, this);
}

Miner::~Miner() {
    stop();
    // validation_running_ = false;
    /*
    for(auto& t : validator_threads_) {
        if(t.joinable()) t.join();
    }
    */
    
    // Stop IO thread
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        io_running_ = false;
        io_cv_.notify_all();
    }
    if (io_thread_.joinable()) io_thread_.join();
    
    if (d_mem_ptrs_) cudaFree(d_mem_ptrs_);
    for (auto* ptr : d_mem_chunks_) {
        if (ptr) cudaFree(ptr);
    }
    if (d_pcs_) cudaFree(d_pcs_);
    if (d_step_counts_) cudaFree(d_step_counts_);
    if (d_stuck_flags_) cudaFree(d_stuck_flags_);
    if (d_pc_histories_) cudaFree(d_pc_histories_);
    if (d_flip_counts_) cudaFree(d_flip_counts_);
    if (d_active_pages_) cudaFree(d_active_pages_);
    // if (d_reset_indices_) cudaFree(d_reset_indices_);
    if (d_saved_milestones_) cudaFree(d_saved_milestones_);
    if (d_seeds_) cudaFree(d_seeds_);
    if (d_max_steps_) cudaFree(d_max_steps_);
    if (d_new_seed_values_) cudaFree(d_new_seed_values_);
}

// Weyl sequence implementation
void Miner::init_weyl_state() {
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::uniform_int_distribution<uint64_t> dist;

    // Init state with random bits
    for (int i = 0; i < WEYL_STATE_WORDS; ++i) {
        weyl_initial_state_[i] = dist(gen);
    }

    // Init increment with random bits, ensure odd
    for (int i = 0; i < WEYL_STATE_WORDS; ++i) {
        weyl_inc_[i] = dist(gen);
    }
    weyl_inc_[0] |= 1; // Ensure LSB is 1 (odd number for full cycle)
    
    std::cout << "Initialized Weyl sequence state." << std::endl;

    // Backup Weyl state to file for reproducibility
    std::ofstream ofs("weyl.bin", std::ios::binary);
    if (ofs.is_open()) {
        ofs.write(reinterpret_cast<const char*>(weyl_initial_state_), sizeof(weyl_initial_state_));
        ofs.write(reinterpret_cast<const char*>(weyl_inc_), sizeof(weyl_inc_));
        std::cout << "Saved Weyl state backup to " << std::filesystem::absolute("weyl.bin") << std::endl;
    }
}

void Miner::compute_weyl_seed(uint64_t* dest, const uint64_t* base, const uint64_t* inc, uint64_t index) {
    // First compute temp = inc * index
    uint64_t temp[WEYL_STATE_WORDS];
    uint64_t carry = 0;
    
    // We treat index as a 64-bit integer.
    // So we multiply the 1024-word 'inc' by the 1-word 'index'.
    for (int i = 0; i < WEYL_STATE_WORDS; ++i) {
        uint64_t prod_hi;
        uint64_t prod_lo = _umul128(inc[i], index, &prod_hi);
        
        // Add previous carry to low part
        unsigned char c1 = _addcarry_u64(0, prod_lo, carry, &prod_lo);
        // Add carry flag to high part to get new carry
        carry = prod_hi + c1;
        
        temp[i] = prod_lo;
    }
    
    // Now dest = base + temp
    unsigned char c = 0;
    for (int i = 0; i < WEYL_STATE_WORDS; ++i) {
        c = _addcarry_u64(c, base[i], temp[i], &dest[i]);
    }
}

void Miner::init_cuda() {

    // Initialize CUDA Streams
    CHECK_CUDA(cudaStreamCreate(&stream0_));
    CHECK_CUDA(cudaStreamCreate(&stream1_));

    // Initialize scan buffers
    CHECK_CUDA(cudaMalloc(&d_reset_counts_, 2 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_save_counts_, 2 * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_reset_indices_buffer_, num_instances_ * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_save_indices_buffer_, num_instances_ * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_save_active_counts_buffer_, num_instances_ * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_save_flip_counts_buffer_, num_instances_ * sizeof(int64_t)));
    
    // Allocate host pinned memory for async copies if possible (or standard vector)
    // For simplicity, using vectors.
    h_reset_indices_buffer_.resize(num_instances_);
    h_save_indices_buffer_.resize(num_instances_);
    h_save_active_counts_buffer_.resize(num_instances_);
    h_save_flip_counts_buffer_.resize(num_instances_);

    size_t chunk_bytes = 512ull * 1024 * 1024;
    if (chunk_bytes < static_cast<size_t>(mem_size_)) {
        chunk_bytes = static_cast<size_t>(mem_size_);
    }
    chunk_bytes = (chunk_bytes / static_cast<size_t>(mem_size_)) * static_cast<size_t>(mem_size_);
    if (chunk_bytes < static_cast<size_t>(mem_size_)) {
        chunk_bytes = static_cast<size_t>(mem_size_);
    }
    size_t instances_per_chunk = chunk_bytes / static_cast<size_t>(mem_size_);
    if (instances_per_chunk < 1) {
        instances_per_chunk = 1;
        chunk_bytes = static_cast<size_t>(mem_size_);
    }
    size_t chunk_count = (static_cast<size_t>(num_instances_) + instances_per_chunk - 1) / instances_per_chunk;
    d_mem_chunks_.clear();
    d_mem_chunks_.reserve(chunk_count);
    for (size_t c = 0; c < chunk_count; ++c) {
        size_t remaining_instances = static_cast<size_t>(num_instances_) - c * instances_per_chunk;
        size_t this_instances = remaining_instances < instances_per_chunk ? remaining_instances : instances_per_chunk;
        size_t this_bytes = this_instances * static_cast<size_t>(mem_size_);
        uint8_t* chunk_ptr = nullptr;
        CHECK_CUDA(cudaMalloc(&chunk_ptr, this_bytes));
        d_mem_chunks_.push_back(chunk_ptr);
    }
    h_mem_ptrs_.resize(num_instances_);
    for (int i = 0; i < num_instances_; ++i) {
        size_t chunk_idx = static_cast<size_t>(i) / instances_per_chunk;
        size_t in_chunk_idx = static_cast<size_t>(i) % instances_per_chunk;
        h_mem_ptrs_[i] = d_mem_chunks_[chunk_idx] + in_chunk_idx * static_cast<size_t>(mem_size_);
    }
    CHECK_CUDA(cudaMalloc(&d_mem_ptrs_, num_instances_ * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_mem_ptrs_, h_mem_ptrs_.data(), num_instances_ * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_pcs_, num_instances_ * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_step_counts_, num_instances_ * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_stuck_flags_, num_instances_ * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_pc_histories_, num_instances_ * HIST_SIZE * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_flip_counts_, num_instances_ * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_active_pages_, num_instances_ * PAGE_BITMAP_SIZE * sizeof(uint32_t)));
    // CHECK_CUDA(cudaMalloc(&d_reset_indices_, num_instances_ * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_saved_milestones_, num_instances_ * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_seeds_, num_instances_ * sizeof(uint64_t)));

    // Allocate max steps counter
    CHECK_CUDA(cudaMalloc(&d_max_steps_, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_max_steps_, 0, sizeof(unsigned long long)));

    CHECK_CUDA(cudaMalloc(&d_new_seed_values_, reset_batch_limit_ * sizeof(uint64_t)));
    
    // Allocate double-buffered base state (2 * 8192 * 8 bytes = 128KB)
    CHECK_CUDA(cudaMalloc(&d_base_state_, 2 * 8192 * sizeof(uint64_t)));
    
    // Upload Weyl increments to constant memory
    upload_weyl_inc(weyl_inc_);

    // Set L1 Cache Preference
    CHECK_CUDA(cudaFuncSetCacheConfig(vm_step_kernel, cudaFuncCachePreferL1));

    // Initialize seeds in batches to save memory
    uint64_t current_offset = state_.gpu_offset;
    size_t batch_size = temp_seeds_buffer_.size() / mem_size_;
    if (batch_size == 0) batch_size = 1;

    std::cout << "Initializing seeds (Batch size: " << batch_size << ")..." << std::endl;
    std::vector<uint64_t> batch_seed_hashes(batch_size);

    for (size_t start_idx = 0; start_idx < (size_t)num_instances_; ) {
        size_t count = std::min(batch_size, (size_t)num_instances_ - start_idx);

        bool restoring = has_checkpoint_seeds_ && checkpoint_seed_offsets_.size() == (size_t)num_instances_;

        if (restoring) {
             for(size_t k=0; k<count; ++k) {
                 uint64_t off = checkpoint_seed_offsets_[start_idx + k];
                 h_seed_offsets_[start_idx + k] = off;
                 generate_seeds(off, 1, temp_seeds_buffer_.data() + k * mem_size_);
                 batch_seed_hashes[k] = hash_seed_memory(temp_seeds_buffer_.data() + k * mem_size_, mem_size_);
             }
        } else {
             for(size_t k=0; k<count; ++k) {
                  h_seed_offsets_[start_idx + k] = current_offset + k;
             }
             generate_seeds(current_offset, count, temp_seeds_buffer_.data());
             for(size_t k=0; k<count; ++k) batch_seed_hashes[k] = hash_seed_memory(temp_seeds_buffer_.data() + k * mem_size_, mem_size_);
             current_offset += count;
        }

        // Copy to GPU
        for (size_t k = 0; k < count; ++k) {
            size_t idx = start_idx + k;
            CHECK_CUDA(cudaMemcpy(h_mem_ptrs_[idx], temp_seeds_buffer_.data() + k * mem_size_, mem_size_, cudaMemcpyHostToDevice));
            h_seeds_[idx] = batch_seed_hashes[k];
        }

        start_idx += count;
    }

    // Update global offset if we generated new seeds (which we did, unless we restored exact state)
    // Since we don't have exact state restore for offsets yet, we always move forward.
    state_.gpu_offset = current_offset;

    CHECK_CUDA(cudaMemcpy(d_seeds_, h_seeds_.data(), num_instances_ * sizeof(uint64_t), cudaMemcpyHostToDevice));
    
    // Reset states
    std::vector<int32_t> all_indices(num_instances_);
    for(int i=0; i<num_instances_; ++i) all_indices[i] = i;
    CHECK_CUDA(cudaMemcpy(d_reset_indices_buffer_, all_indices.data(), num_instances_ * sizeof(int32_t), cudaMemcpyHostToDevice));
    
    // Launch reset kernel
    int threads = 256;
    int blocks = (num_instances_ + threads - 1) / threads;
    reset_instances_kernel<<<blocks, threads>>>(
        d_reset_indices_buffer_, num_instances_, 
        d_pcs_, d_step_counts_, d_stuck_flags_, 
        d_flip_counts_, d_saved_milestones_, d_pc_histories_, d_active_pages_, d_seeds_, nullptr
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    
    if (has_checkpoint_seeds_ && checkpoint_pcs_.size() == static_cast<size_t>(num_instances_) &&
        checkpoint_step_counts_.size() == static_cast<size_t>(num_instances_)) {
        CHECK_CUDA(cudaMemcpy(d_pcs_, checkpoint_pcs_.data(), num_instances_ * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_step_counts_, checkpoint_step_counts_.data(), num_instances_ * sizeof(int64_t), cudaMemcpyHostToDevice));
        h_pcs_ = checkpoint_pcs_;
        h_step_counts_ = checkpoint_step_counts_;
        if (checkpoint_saved_milestones_.size() == static_cast<size_t>(num_instances_)) {
            h_saved_milestones_ = checkpoint_saved_milestones_;
            CHECK_CUDA(cudaMemcpy(d_saved_milestones_, h_saved_milestones_.data(), num_instances_ * sizeof(int64_t), cudaMemcpyHostToDevice));
        }
    }
}

// void Miner::generate_seeds(uint64_t start_offset, int count, uint8_t* host_mem, std::vector<uint64_t>* out_seeds) {
void Miner::generate_seeds(uint64_t start_offset, int count, uint8_t* host_mem) {
    // Weyl sequence generation
    uint64_t seed_storage[WEYL_STATE_WORDS];
    
    for (int i = 0; i < count; ++i) {
        uint64_t idx = start_offset + i;
        compute_weyl_seed(seed_storage, weyl_initial_state_, weyl_inc_, idx);
        
        uint8_t* dest = host_mem + i * mem_size_;
        
        // Copy 8KB state
        int copy_size = std::min(mem_size_, (int)sizeof(seed_storage));
        std::memcpy(dest, seed_storage, copy_size);
        
        // Repeat to fill remaining memory
        for (int offset = copy_size; offset < mem_size_; offset += copy_size) {
            int chunk = std::min(mem_size_ - offset, copy_size);
            std::memcpy(dest + offset, seed_storage, chunk);
        }
    }

    /* Old SHA-512 implementation commented out
    if (out_seeds && out_seeds->size() < static_cast<size_t>(count)) {
        out_seeds->resize(count);
    }

    int chunks = mem_size_ / 8;
    
    // Using OpenMP if available would be good here, but standard loop for now
    for (int i = 0; i < count; ++i) {
        uint64_t seed_val = start_offset + i;
        uint8_t* target = host_mem + (size_t)i * mem_size_;
        
        // SHA-512 to init PRNG
        uint8_t input[8];
        for(int k=0; k<8; ++k) input[k] = (seed_val >> (k*8)) & 0xFF;
        
        uint8_t digest[64];
        SHA512::hash(input, 8, digest);
        
        uint64_t prng_state = 0;
        for(int k=0; k<8; ++k) prng_state |= ((uint64_t)digest[k] << (k*8));
        
        if (prng_state == 0) prng_state = 0xCAFEBABE12345678ULL;
        
        // Fill memory using SplitMix64
        uint64_t* target64 = (uint64_t*)target;
        uint64_t s = prng_state;
        for (int j = 0; j < chunks; ++j) {
            uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            target64[j] = z ^ (z >> 31);
        }
        
        if (out_seeds) {
            (*out_seeds)[i] = hash_seed_memory(target, mem_size_);
        }
    }
    */
}

void Miner::stop() {
    running_ = false;
}

void Miner::process_stream_batch(cudaStream_t stream, int stream_idx, int start_idx, int count) {
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    
    // 1. Run VM step
    // Pointer arithmetic for this batch
    vm_step_kernel<<<blocks, threads, 0, stream>>>(
        d_mem_ptrs_ + start_idx, 
        d_pcs_ + start_idx, 
        d_step_counts_ + start_idx, 
        d_stuck_flags_ + start_idx, 
        d_pc_histories_ + (size_t)start_idx * HIST_SIZE, 
        d_flip_counts_ + start_idx, 
        d_active_pages_ + (size_t)start_idx * PAGE_BITMAP_SIZE, 
        count, 
        steps_per_batch_
    );
    
    // 2. Clear counters for this stream
    CHECK_CUDA(cudaMemsetAsync(d_reset_counts_ + stream_idx, 0, sizeof(int), stream));
    CHECK_CUDA(cudaMemsetAsync(d_save_counts_ + stream_idx, 0, sizeof(int), stream));
    
    // 3. Scan candidates
    // We use start_idx as offset for buffers if we split them
    // Here we use a split strategy: 
    // Stream 0 uses buffer[0...half], Stream 1 uses buffer[half...end]
    // The pointer passed to kernel is base + start_idx. 
    // The kernel writes to index 0...count. 
    // So we pass d_reset_indices_buffer_ + start_idx.
    
    scan_candidates_kernel<<<blocks, threads, 0, stream>>>(
        d_step_counts_ + start_idx,
        d_stuck_flags_ + start_idx,
        d_saved_milestones_ + start_idx,
        nullptr, // seed_offsets not needed
        d_active_pages_ + (size_t)start_idx * PAGE_BITMAP_SIZE,
        d_flip_counts_ + start_idx,
        count,
        d_reset_counts_ + stream_idx,
        d_reset_indices_buffer_ + start_idx,
        d_save_counts_ + stream_idx,
        d_save_indices_buffer_ + start_idx,
        d_save_active_counts_buffer_ + start_idx,
        d_save_flip_counts_buffer_ + start_idx,
        d_max_steps_
    );
    
    // 4. Copy counters back to host (Async)
    CHECK_CUDA(cudaMemcpyAsync(&h_reset_counts_[stream_idx], d_reset_counts_ + stream_idx, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&h_save_counts_[stream_idx], d_save_counts_ + stream_idx, sizeof(int), cudaMemcpyDeviceToHost, stream));
}

void Miner::run() {
    init_cuda();
    running_ = true;
    start_time_ = std::chrono::steady_clock::now();
    
    int threads = 256;
    // int blocks calculated per stream
    
    auto last_print_time = std::chrono::steady_clock::now();
    auto last_checkpoint_time = std::chrono::steady_clock::now();
    auto last_stat_copy_time = std::chrono::steady_clock::now();
    uint64_t steps_since_print = 0;
    int64_t current_max_steps = 0;

    std::cout << "Miner running with " << num_instances_ << " instances (Double Buffered Async)..." << std::endl;
    std::cout << "Starting from offset: " << state_.gpu_offset << std::endl;

    while (running_) {
        int half = num_instances_ / 2;
        int count0 = half;
        int count1 = num_instances_ - half;
        
        // Launch both streams
        process_stream_batch(stream0_, 0, 0, count0);
        process_stream_batch(stream1_, 1, half, count1);
        
        // --- Process Stream 0 ---
        CHECK_CUDA(cudaStreamSynchronize(stream0_));
        
        int r_count0 = h_reset_counts_[0];
        int s_count0 = h_save_counts_[0];
        
        // Handle Saves S0
        if (s_count0 > 0) {
             CHECK_CUDA(cudaMemcpy(h_save_indices_buffer_.data(), d_save_indices_buffer_, s_count0 * sizeof(int32_t), cudaMemcpyDeviceToHost));
             CHECK_CUDA(cudaMemcpy(h_save_active_counts_buffer_.data(), d_save_active_counts_buffer_, s_count0 * sizeof(int32_t), cudaMemcpyDeviceToHost));
             CHECK_CUDA(cudaMemcpy(h_save_flip_counts_buffer_.data(), d_save_flip_counts_buffer_, s_count0 * sizeof(int64_t), cudaMemcpyDeviceToHost));

             for(int k=0; k<s_count0; ++k) {
                 int idx = h_save_indices_buffer_[k];
                 int active = h_save_active_counts_buffer_[k];
                 int64_t flips = h_save_flip_counts_buffer_[k];
                 
                 // Directly process the seed synchronously
                 process_found_seed(h_seed_offsets_[idx], 1000000, active, flips);
                 
                 state_.total_seeds_saved.fetch_add(1);
                 state_.count_L1.fetch_add(1);
                 h_saved_milestones_[idx] = 1000000;
             }
             
             // Update milestones on GPU
             int s_blocks = (s_count0 + threads - 1) / threads;
             save_milestones_kernel<<<s_blocks, threads, 0, stream0_>>>(
                 d_save_indices_buffer_, s_count0, d_step_counts_, d_saved_milestones_
             );
        }

        // Handle Resets S0
        if (r_count0 > 0) {
            // Copy indices (Synchronous because vector is pageable)
            CHECK_CUDA(cudaMemcpy(h_reset_indices_buffer_.data(), d_reset_indices_buffer_, r_count0 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            
            state_.total_eliminated_seeds.fetch_add(r_count0);
            
            // 1. Compute Base State on Host
            static std::vector<uint64_t> temp_base0(8192);
            compute_weyl_seed(temp_base0.data(), weyl_initial_state_, weyl_inc_, state_.gpu_offset);
            
            // 2. Upload Base State (Stream 0 slot)
            CHECK_CUDA(cudaMemcpyAsync(d_base_state_, temp_base0.data(), 8192 * sizeof(uint64_t), cudaMemcpyHostToDevice, stream0_));
            
            // 3. Generate Seeds (GPU)
            int r_blocks = (r_count0 + 256 - 1) / 256;
            generate_seeds_kernel<<<r_blocks, 256, 0, stream0_>>>(
                d_mem_ptrs_,
                d_reset_indices_buffer_, 
                d_base_state_,
                d_seeds_,
                r_count0
            );
            
            // 4. Reset Instances
            reset_instances_kernel<<<r_blocks, 256, 0, stream0_>>>(
                d_reset_indices_buffer_, r_count0,
                d_pcs_, d_step_counts_, d_stuck_flags_,
                d_flip_counts_, d_saved_milestones_, d_pc_histories_, d_active_pages_,
                nullptr, nullptr
            );

            // Update offsets on host
            uint64_t current_offset = state_.gpu_offset;
            for(int k=0; k<r_count0; ++k) {
                h_seed_offsets_[h_reset_indices_buffer_[k]] = current_offset + k;
            }
            
            // Check overflow
            if (std::numeric_limits<uint64_t>::max() - r_count0 < state_.gpu_offset) {
                unsigned char c = 0;
                for (int i = 0; i < WEYL_STATE_WORDS - 1; ++i) {
                     c = _addcarry_u64(c, weyl_initial_state_[i+1], weyl_inc_[i], &weyl_initial_state_[i+1]);
                }
                std::cout << "\n[INFO] 64-bit Index Overflow! Advanced Weyl Base State." << std::endl;
            }
            state_.gpu_offset += r_count0;
        }

        // --- Process Stream 1 ---
        CHECK_CUDA(cudaStreamSynchronize(stream1_));
        
        int r_count1 = h_reset_counts_[1];
        int s_count1 = h_save_counts_[1];
        
        if (s_count1 > 0) {
             CHECK_CUDA(cudaMemcpy(h_save_indices_buffer_.data(), d_save_indices_buffer_ + half, s_count1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
             CHECK_CUDA(cudaMemcpy(h_save_active_counts_buffer_.data(), d_save_active_counts_buffer_ + half, s_count1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
             CHECK_CUDA(cudaMemcpy(h_save_flip_counts_buffer_.data(), d_save_flip_counts_buffer_ + half, s_count1 * sizeof(int64_t), cudaMemcpyDeviceToHost));
             
             for(int k=0; k<s_count1; ++k) h_save_indices_buffer_[k] += half; // Globalize for Host use
             
             for(int k=0; k<s_count1; ++k) {
                 int idx = h_save_indices_buffer_[k];
                 int active = h_save_active_counts_buffer_[k];
                 int64_t flips = h_save_flip_counts_buffer_[k];
                 
                 // Directly process the seed synchronously
                 process_found_seed(h_seed_offsets_[idx], 1000000, active, flips);
                 
                 state_.total_seeds_saved.fetch_add(1);
                 state_.count_L1.fetch_add(1);
                 h_saved_milestones_[idx] = 1000000;
             }
             
             int s_blocks = (s_count1 + threads - 1) / threads;
             // Use local indices (in d_save_indices_buffer_ + half) and offset arrays
             save_milestones_kernel<<<s_blocks, threads, 0, stream1_>>>(
                 d_save_indices_buffer_ + half, s_count1, d_step_counts_ + half, d_saved_milestones_ + half
             );
        }
        
        if (r_count1 > 0) {
            CHECK_CUDA(cudaMemcpy(h_reset_indices_buffer_.data(), d_reset_indices_buffer_ + half, r_count1 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            
            // Adjust indices: Stream 1 indices are relative to global start?
            // scan_candidates_kernel was called with `d_step_counts_ + half`.
            // So `threadIdx` 0 corresponds to `half`.
            // The kernel writes `idx = block*dim + thread`.
            // So `idx` is 0...count1.
            // We need to add `half` to get global index for Host usage.
            for(int k=0; k<r_count1; ++k) h_reset_indices_buffer_[k] += half;
            
            state_.total_eliminated_seeds.fetch_add(r_count1);
            
            // 1. Compute Base State on Host
            static std::vector<uint64_t> temp_base1(8192);
            compute_weyl_seed(temp_base1.data(), weyl_initial_state_, weyl_inc_, state_.gpu_offset);

            // 2. Upload Base State (Stream 1 slot)
            CHECK_CUDA(cudaMemcpyAsync(d_base_state_ + 8192, temp_base1.data(), 8192 * sizeof(uint64_t), cudaMemcpyHostToDevice, stream1_));

            // 3. Generate Seeds (GPU)
            int r_blocks = (r_count1 + 256 - 1) / 256;
            // Pass pointers offset by 'half' so local indices [0..count1] map correctly
            generate_seeds_kernel<<<r_blocks, 256, 0, stream1_>>>(
                d_mem_ptrs_ + half,
                d_reset_indices_buffer_ + half,
                d_base_state_ + 8192,
                d_seeds_ + half,
                r_count1
            );
            
            // 4. Reset Instances
            reset_instances_kernel<<<r_blocks, 256, 0, stream1_>>>(
                d_reset_indices_buffer_ + half, r_count1,
                d_pcs_ + half, d_step_counts_ + half, d_stuck_flags_ + half,
                d_flip_counts_ + half, d_saved_milestones_ + half, 
                d_pc_histories_ + (size_t)half * HIST_SIZE, 
                d_active_pages_ + (size_t)half * PAGE_BITMAP_SIZE, 
                nullptr, nullptr
            );

            // Update offsets on host
            uint64_t current_offset = state_.gpu_offset;
            for(int k=0; k<r_count1; ++k) {
                h_seed_offsets_[h_reset_indices_buffer_[k]] = current_offset + k;
            }
            
            if (std::numeric_limits<uint64_t>::max() - r_count1 < state_.gpu_offset) {
                unsigned char c = 0;
                for (int i = 0; i < WEYL_STATE_WORDS - 1; ++i) {
                     c = _addcarry_u64(c, weyl_initial_state_[i+1], weyl_inc_[i], &weyl_initial_state_[i+1]);
                }
                std::cout << "\n[INFO] 64-bit Index Overflow! Advanced Weyl Base State." << std::endl;
            }
            state_.gpu_offset += r_count1;
        }
        
        // Update stats
        steps_since_print += steps_per_batch_;
        state_.total_processed_steps.fetch_add((uint64_t)num_instances_ * steps_per_batch_);
        
        auto now = std::chrono::steady_clock::now();
        
        // Periodic Stats Copy (for UI) - Every 1 second
        if (std::chrono::duration_cast<std::chrono::seconds>(now - last_stat_copy_time).count() >= 1) {
            // Read max steps from GPU (atomicMax accumulation)
            unsigned long long max_val = 0;
            CHECK_CUDA(cudaMemcpy(&max_val, d_max_steps_, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            current_max_steps = (int64_t)max_val;
            
            // Update historical max
            int64_t old_max = state_.max_steps_history.load();
            while (current_max_steps > old_max && !state_.max_steps_history.compare_exchange_weak(old_max, current_max_steps));
            
            // Reset max steps on GPU for next window
            CHECK_CUDA(cudaMemset(d_max_steps_, 0, sizeof(unsigned long long)));

            // Note: We skip copying full h_step_counts_ here to save bandwidth.
            // h_step_counts_ is only needed for checkpointing now.
            
            last_stat_copy_time = now;
        }

        // Print stats
        if (std::chrono::duration_cast<std::chrono::seconds>(now - last_print_time).count() >= 1) {
            double mips = (double)steps_since_print * num_instances_ / 1e6;

            // Calculate cumulative time
            double current_cumulative = state_.cumulative_time_sec + std::chrono::duration<double>(now - start_time_).count();
            uint64_t total_seconds = static_cast<uint64_t>(current_cumulative);
            int hours = total_seconds / 3600;
            int minutes = (total_seconds % 3600) / 60;
            int seconds = total_seconds % 60;

            std::cout << "\r" 
                      << std::fixed << std::setprecision(1) << mips << "M/s | "
                      << "Drp:" << state_.total_eliminated_seeds.load() << " | "
                      << "Saved:" << state_.total_seeds_saved.load() << " | "
                      << "Max:" << state_.max_steps_history.load() << " | "
                      << "T:" << std::setfill('0') << std::setw(2) << hours << ":" 
                      << std::setw(2) << minutes << ":" << std::setw(2) << seconds 
                      << "   " << std::flush;
            
            steps_since_print = 0;
            last_print_time = now;
        }
        
        // Checkpoint
        if (std::chrono::duration_cast<std::chrono::seconds>(now - last_checkpoint_time).count() >= 60) {
            // Need to sync everything before checkpointing?
            // We are synced here (both streams synced).
            save_checkpoint();
            last_checkpoint_time = now;
        }
    }
    
    std::cout << "\nSaving final checkpoint to " << std::filesystem::absolute(checkpoint_file_) << "..." << std::endl;
    save_checkpoint();
}


void Miner::save_checkpoint() {
    // Atomic checkpointing: Write to temp file first, then rename.
    // This prevents corruption if the process crashes during write.
    std::string temp_file = checkpoint_file_ + ".tmp";
    
    CHECK_CUDA(cudaMemcpy(h_pcs_.data(), d_pcs_, num_instances_ * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_step_counts_.data(), d_step_counts_, num_instances_ * sizeof(int64_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_seeds_.data(), d_seeds_, num_instances_ * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    
    std::ofstream ofs(temp_file, std::ios::binary);
    if (ofs.is_open()) {
        ofs.write(reinterpret_cast<const char*>(&state_.gpu_offset), sizeof(state_.gpu_offset));
        uint64_t total_seeds_saved = state_.total_seeds_saved.load();
        uint64_t total_eliminated_seeds = state_.total_eliminated_seeds.load();
        uint64_t total_processed_steps = state_.total_processed_steps.load();
        uint64_t count_L1 = state_.count_L1.load();
        uint64_t count_L2 = state_.count_L2.load();
        uint64_t count_L3 = state_.count_L3.load();
        ofs.write(reinterpret_cast<const char*>(&total_seeds_saved), sizeof(total_seeds_saved));
        ofs.write(reinterpret_cast<const char*>(&total_eliminated_seeds), sizeof(total_eliminated_seeds));
        ofs.write(reinterpret_cast<const char*>(&total_processed_steps), sizeof(total_processed_steps));
        // Save graded stats
        ofs.write(reinterpret_cast<const char*>(&count_L1), sizeof(count_L1));
        ofs.write(reinterpret_cast<const char*>(&count_L2), sizeof(count_L2));
        ofs.write(reinterpret_cast<const char*>(&count_L3), sizeof(count_L3));
        uint64_t instance_count = static_cast<uint64_t>(num_instances_);
        ofs.write(reinterpret_cast<const char*>(&instance_count), sizeof(instance_count));
        ofs.write(reinterpret_cast<const char*>(h_seeds_.data()), num_instances_ * sizeof(uint64_t));
        ofs.write(reinterpret_cast<const char*>(h_pcs_.data()), num_instances_ * sizeof(int32_t));
        ofs.write(reinterpret_cast<const char*>(h_step_counts_.data()), num_instances_ * sizeof(int64_t));
        ofs.write(reinterpret_cast<const char*>(h_saved_milestones_.data()), num_instances_ * sizeof(int64_t));
        // Save offsets
        ofs.write(reinterpret_cast<const char*>(h_seed_offsets_.data()), num_instances_ * sizeof(uint64_t));
        
        // Save Weyl state
        ofs.write(reinterpret_cast<const char*>(weyl_initial_state_), sizeof(weyl_initial_state_));
        ofs.write(reinterpret_cast<const char*>(weyl_inc_), sizeof(weyl_inc_));
        
        // Save cumulative time (Append at end for backward compatibility)
        double current_total_time = state_.cumulative_time_sec;
        if (running_) {
             current_total_time += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        }
        ofs.write(reinterpret_cast<const char*>(&current_total_time), sizeof(current_total_time));
        
        // Save Max History (Append at end for backward compatibility)
        int64_t max_hist = state_.max_steps_history.load();
        ofs.write(reinterpret_cast<const char*>(&max_hist), sizeof(max_hist));
        
        // Flush and close to ensure data is on disk
        ofs.flush();
        ofs.close();
        
        // Atomic rename
        // std::filesystem::rename is atomic on POSIX, and generally safe on Windows (MoveFileEx)
        try {
            std::filesystem::rename(temp_file, checkpoint_file_);
            // std::cout << "Checkpoint saved successfully." << std::endl;
        } catch (const std::filesystem::filesystem_error& e) {
            std::cerr << "Error renaming checkpoint file: " << e.what() << std::endl;
        }
    }
    
    // No need to save pending_validation_file_ as we removed the queue
}

void Miner::load_checkpoint() {
    std::ifstream ifs(checkpoint_file_, std::ios::binary);
    if (ifs.is_open()) {
        ifs.read(reinterpret_cast<char*>(&state_.gpu_offset), sizeof(state_.gpu_offset));
        uint64_t total_seeds_saved = 0;
        uint64_t total_eliminated_seeds = 0;
        uint64_t total_processed_steps = 0;
        ifs.read(reinterpret_cast<char*>(&total_seeds_saved), sizeof(total_seeds_saved));
        ifs.read(reinterpret_cast<char*>(&total_eliminated_seeds), sizeof(total_eliminated_seeds));
        ifs.read(reinterpret_cast<char*>(&total_processed_steps), sizeof(total_processed_steps));
        state_.total_seeds_saved.store(total_seeds_saved);
        state_.total_eliminated_seeds.store(total_eliminated_seeds);
        state_.total_processed_steps.store(total_processed_steps);
        
        // Try read graded stats (backward compatibility check)
        if (ifs.peek() != EOF) {
             uint64_t count_L1 = 0;
             uint64_t count_L2 = 0;
             uint64_t count_L3 = 0;
             ifs.read(reinterpret_cast<char*>(&count_L1), sizeof(count_L1));
             ifs.read(reinterpret_cast<char*>(&count_L2), sizeof(count_L2));
             ifs.read(reinterpret_cast<char*>(&count_L3), sizeof(count_L3));
             state_.count_L1.store(count_L1);
             state_.count_L2.store(count_L2);
             state_.count_L3.store(count_L3);
        }
        
        if (ifs.peek() != EOF) {
            uint64_t instance_count = 0;
            ifs.read(reinterpret_cast<char*>(&instance_count), sizeof(instance_count));
            if (ifs.good() && instance_count == static_cast<uint64_t>(num_instances_)) {
                checkpoint_seeds_.resize(num_instances_);
                checkpoint_pcs_.resize(num_instances_);
                checkpoint_step_counts_.resize(num_instances_);
                checkpoint_saved_milestones_.resize(num_instances_);
                ifs.read(reinterpret_cast<char*>(checkpoint_seeds_.data()), num_instances_ * sizeof(uint64_t));
                ifs.read(reinterpret_cast<char*>(checkpoint_pcs_.data()), num_instances_ * sizeof(int32_t));
                ifs.read(reinterpret_cast<char*>(checkpoint_step_counts_.data()), num_instances_ * sizeof(int64_t));
                if (ifs.peek() != EOF) {
                    ifs.read(reinterpret_cast<char*>(checkpoint_saved_milestones_.data()), num_instances_ * sizeof(int64_t));
                }
                
                // Read offsets
                if (ifs.peek() != EOF) {
                    checkpoint_seed_offsets_.resize(num_instances_);
                    ifs.read(reinterpret_cast<char*>(checkpoint_seed_offsets_.data()), num_instances_ * sizeof(uint64_t));
                }

                bool weyl_loaded = false;
                if (ifs.peek() != EOF) {
                    ifs.read(reinterpret_cast<char*>(weyl_initial_state_), sizeof(weyl_initial_state_));
                    if (ifs.good()) {
                         ifs.read(reinterpret_cast<char*>(weyl_inc_), sizeof(weyl_inc_));
                         if (ifs.good()) weyl_loaded = true;
                    }
                }

                if (ifs.good() && weyl_loaded) {
                    has_checkpoint_seeds_ = true;
                } else {
                    checkpoint_seeds_.clear();
                    checkpoint_pcs_.clear();
                    checkpoint_step_counts_.clear();
                    checkpoint_saved_milestones_.clear();
                    checkpoint_seed_offsets_.clear();
                    has_checkpoint_seeds_ = false;
                    std::cout << "Checkpoint incompatible or incomplete. Starting fresh." << std::endl;
                }

                // Try read cumulative time (Appended at end)
                if (ifs.peek() != EOF) {
                    double loaded_time = 0.0;
                    ifs.read(reinterpret_cast<char*>(&loaded_time), sizeof(loaded_time));
                    if (ifs.good()) {
                        state_.cumulative_time_sec = loaded_time;
                    }
                }
                
                // Try read Max History (Appended after time)
                if (ifs.peek() != EOF) {
                    int64_t max_hist = 0;
                    ifs.read(reinterpret_cast<char*>(&max_hist), sizeof(max_hist));
                    if (ifs.good()) {
                        state_.max_steps_history.store(max_hist);
                    }
                }
            }
        }
        // Removed seed_counter_ and seed_mems loading logic
        
        std::cout << "Checkpoint loaded. Resuming from offset " << state_.gpu_offset << std::endl;
    }
    
    // Removed pending validation loading logic
}

void Miner::process_found_seed(uint64_t seed_offset, int64_t initial_steps, int active_pages, int64_t flip_count) {
     // uint64_t seed_val;
     // We need to recompute the seed value from offset
     // This is cheap compared to I/O
     // compute_weyl_seed requires an array
    
    // ... Actually we can't easily recompute the seed value without a buffer.
    // However, the `save_found_seed` function expects `seed_val`.
    // BUT, wait, `save_found_seed` writes `rec.seed_offset = seed_val`.
    // And `process_found_seed` is called with `h_seed_offsets_[idx]`.
    // So the first argument is actually the OFFSET, not the value.
    // Let's check `save_found_seed` implementation.
    // rec.seed_offset = seed_val; -> Yes, it stores the offset.
    // So we don't need the actual 65536-bit seed value for the record, just the offset.
    
    // CPU Simulation was removed, so we don't have `active_pages` and `flip_count` from CPU.
    // BUT we now pass them from GPU!
    
    int grade = 0;
    std::string label = "Unknown";
    std::string category = "Unknown";

    // Grade based on the steps reported by GPU
    if (initial_steps >= 100000000) { // L3
        grade = 3;
        label = "L3_100M+";
        category = "L3";
    } else if (initial_steps >= 10000000) { // L2
        grade = 2;
        label = "L2_10M+";
        category = "L2";
    } else if (initial_steps >= 1000000) { // L1
        grade = 1;
        label = "L1_1M+";
        category = "L1";
    }

    if (grade > 0) {
        save_found_seed(seed_offset, initial_steps, grade, label, category, active_pages, flip_count);
    }
}

// Removed process_validation_queue function entirely
/*
void Miner::process_validation_queue() {
    // ...
}
*/

void Miner::save_found_seed(uint64_t seed_val, int64_t steps, int grade, const std::string& label, const std::string& category, int active_pages, int64_t flip_count) {
    // Open in append mode
    // Write to dedicated binary database (High Performance)
    SolutionRecord rec;
    rec.seed_offset = seed_val;
    rec.steps = steps;
    rec.timestamp = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    rec.grade = grade;
    rec.active_pages = active_pages;
    rec.flip_count = flip_count;
    std::strncpy(rec.category, category.c_str(), sizeof(rec.category)-1);
    rec.category[sizeof(rec.category)-1] = '\0';
    
    // Push to IO queue
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        solutions_queue_.push(rec);
    }
    io_cv_.notify_one();

    // Write to CSV (Disabled for performance)
    /*
    static std::mutex csv_mutex;
    std::lock_guard<std::mutex> lock(csv_mutex);
    std::ofstream ofs(solutions_file_, std::ios::app);
    if (ofs.is_open()) {
        ofs << std::hex << seed_val << std::dec << "," 
            << steps << "," 
            << grade << ","
            << label << ","
            << category << ","
            << active_pages << ","
            << flip_count << "\n";
    }
    */
}

void Miner::io_loop() {
    while (io_running_) {
        std::vector<SolutionRecord> batch;
        {
            std::unique_lock<std::mutex> lock(io_mutex_);
            io_cv_.wait(lock, [this] { return !solutions_queue_.empty() || !io_running_; });
            
            while (!solutions_queue_.empty() && batch.size() < 1000) {
                batch.push_back(solutions_queue_.front());
                solutions_queue_.pop();
            }
        }
        
        if (!batch.empty()) {
            for (const auto& rec : batch) {
                db_.write(rec);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// CPU VM Implementation for Validation
// -----------------------------------------------------------------------------
// Helper for CPU VM
inline uint16_t read_addr_cpu(const uint8_t* mem, int start) {
    uint16_t val = 0;
    for (int i = 0; i < 16; ++i) {
        int pos = (start + i) & 0xFFFF;
        val = (val << 1) | mem[pos];
    }
    return val;
}

// -----------------------------------------------------------------------------
// Legacy SHA-512 Seed Generation (Used for tests only)
// -----------------------------------------------------------------------------
/*
void Miner::GenerateSeedMemory(uint64_t seed_val, int mem_size, std::vector<uint8_t>& out_mem) {
    out_mem.resize(mem_size);
    
    // SHA-512 to init PRNG
    uint8_t input[8];
    for(int k=0; k<8; ++k) input[k] = (seed_val >> (k*8)) & 0xFF;
    
    uint8_t digest[64];
    SHA512::hash(input, 8, digest);
    
    uint64_t prng_state = 0;
    for(int k=0; k<8; ++k) prng_state |= ((uint64_t)digest[k] << (k*8));
    
    if (prng_state == 0) prng_state = 0xCAFEBABE12345678ULL;
    
    // Fill memory using SplitMix64
    int chunks = mem_size / 8;
    uint64_t* target64 = (uint64_t*)out_mem.data();
    uint64_t s = prng_state;
    for (int j = 0; j < chunks; ++j) {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        target64[j] = z ^ (z >> 31);
    }
}
*/
void Miner::GenerateSeedMemory(uint64_t seed_val, int mem_size, std::vector<uint8_t>& out_mem) {
    // Legacy implementation commented out.
    // Use generate_seeds (Weyl sequence) instead.
    // This function is kept for signature compatibility if needed, but should not be called.
    std::cerr << "Error: Legacy GenerateSeedMemory called!" << std::endl;
    out_mem.resize(mem_size);
    std::memset(out_mem.data(), 0, mem_size);
}

void Miner::RunCpuVm(std::vector<uint8_t>& mem, int32_t& pc, int64_t& steps, int64_t max_steps) {
    while (steps < max_steps) {
        uint8_t opcode = mem[pc];
        
        if (opcode == 0) {
            uint16_t p = read_addr_cpu(mem.data(), pc + 1);
            uint16_t a = read_addr_cpu(mem.data(), pc + 17);
            uint16_t b = read_addr_cpu(mem.data(), pc + 33);
            
            uint8_t old_val = mem[p];
            mem[p] = 1 - old_val;
            pc = (old_val == 0) ? a : b;
        } else {
            uint16_t s_addr = read_addr_cpu(mem.data(), pc + 1);
            uint16_t d_addr = read_addr_cpu(mem.data(), pc + 17);
            uint16_t a = read_addr_cpu(mem.data(), pc + 33);
            uint16_t b = read_addr_cpu(mem.data(), pc + 49);
            
            mem[d_addr] = mem[s_addr];
            pc = (mem[d_addr] == 0) ? a : b;
        }
        
        steps++;
    }
}

void Miner::run_cpu_simulation(std::vector<uint8_t>& mem, int32_t& pc, int64_t& steps, int64_t max_steps) {
    RunCpuVm(mem, pc, steps, max_steps);
}

// Added back run_cpu_vm_with_metrics helper for use in process_found_seed if we want metrics
// But process_found_seed currently calls run_cpu_simulation. 
// We should update process_found_seed to use metrics if we want them.
// For now, let's just comment out the unused parts.
/*
static void run_cpu_vm_with_metrics(std::vector<uint8_t>& mem, int32_t& pc, int64_t& steps, int64_t max_steps, int64_t& flip_count, uint32_t* active_pages) {
    // ...
}
*/

/*
            if (steps >= 1000000) {
                run_cpu_vm_with_metrics(temp_mem, pc, steps, 10000000, flip_count, active_pages);

                if (steps >= 10000000) {
                    state_.count_L2.fetch_add(1);
                    run_cpu_vm_with_metrics(temp_mem, pc, steps, 100000000, flip_count, active_pages);
                }

                if (steps >= 100000000) {
                    state_.count_L3.fetch_add(1);
                }

                int active_pages_count = 0;
                for (int i = 0; i < PAGE_BITMAP_SIZE; ++i) {
                    active_pages_count += count_bits_u32(active_pages[i]);
                }
                double flip_rate = steps > 0 ? static_cast<double>(flip_count) / static_cast<double>(steps) : 0.0;
                std::string category;
                if (active_pages_count >= 64 && flip_rate >= 0.4) {
                    category = "dense";
                } else if (active_pages_count >= 16) {
                    category = "medium";
                } else {
                    category = "sparse";
                }

                if (steps >= 100000000) {
                    save_found_seed(item.seed_offset, steps, 3, "L3", category, active_pages_count, flip_count);
                } else if (steps >= 10000000) {
                    save_found_seed(item.seed_offset, steps, 2, "L2", category, active_pages_count, flip_count);
                } else {
                    save_found_seed(item.seed_offset, steps, 1, "L1", category, active_pages_count, flip_count);
                }
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}
*/
