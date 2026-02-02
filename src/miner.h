#ifndef MINER_H
#define MINER_H

#include <vector>
#include <cstdint>
#include <atomic>
#include <thread>
#include <mutex>
#include <queue>
#include <string>
#include <chrono>
#include <cuda_runtime.h>
#include "database.h"

struct MinerState {
    uint64_t gpu_offset; // Used as Weyl sequence index
    std::atomic<uint64_t> total_seeds_saved;
    std::atomic<uint64_t> total_processed_steps;
    std::atomic<uint64_t> total_eliminated_seeds;
    double cumulative_time_sec;
    
    // Graded stats
    std::atomic<uint64_t> count_L1; // > 1M (GPU Found)
    std::atomic<uint64_t> count_L2; // > 10M
    std::atomic<uint64_t> count_L3; // > 100M
    
    // History Max Steps
    std::atomic<int64_t> max_steps_history;
};

class Miner {
public:
    Miner(int num_instances, int mem_size, int steps_per_batch);
    ~Miner();

    void run();
    void stop();
    static void GenerateSeedMemory(uint64_t seed_val, int mem_size, std::vector<uint8_t>& out_mem);
    static void RunCpuVm(std::vector<uint8_t>& mem, int32_t& pc, int64_t& steps, int64_t max_steps);

private:
    void init_cuda();
    // New PRNG based generation
    // void generate_seeds(uint64_t start_offset, int count, uint8_t* host_mem, std::vector<uint64_t>* out_seeds);
    void generate_seeds(uint64_t start_offset, int count, uint8_t* host_mem); // Updated for Weyl

    void save_checkpoint();
    void load_checkpoint();
    void save_found_seed(uint64_t seed_val, int64_t steps, int grade, const std::string& label, const std::string& category, int active_pages, int64_t flip_count);
    
    // CPU Validation
    void run_cpu_simulation(std::vector<uint8_t>& mem, int32_t& pc, int64_t& steps, int64_t max_steps);
    // void process_validation_queue(); // Removed
    void process_found_seed(uint64_t seed_offset, int64_t initial_steps, int active_pages = 0, int64_t flip_count = 0); // New synchronous handler
    void init_weyl_state();
    void compute_weyl_seed(uint64_t* dest, const uint64_t* base, const uint64_t* inc, uint64_t index);

    int num_instances_;
    int mem_size_;
    bool running_;
    int steps_per_batch_;
    
    std::chrono::time_point<std::chrono::steady_clock> start_time_;
    
    const std::string checkpoint_file_ = "checkpoint.dat";
    const std::string solutions_file_ = "solutions.csv";
    const std::string pending_validation_file_ = "pending_validation.csv";

    MinerState state_;
    
    // Weyl sequence state (65536 bits = 8192 bytes = 1024 uint64_t)
    // Updated to 65536 bits (8192 uint64_t) for full 64KB coverage
    static const int WEYL_STATE_WORDS = 8192;
    uint64_t weyl_initial_state_[WEYL_STATE_WORDS];
    uint64_t weyl_inc_[WEYL_STATE_WORDS];

    uint8_t** d_mem_ptrs_;
    std::vector<uint8_t*> d_mem_chunks_;
    std::vector<uint8_t*> h_mem_ptrs_;
    int32_t* d_pcs_;
    int64_t* d_step_counts_;
    uint8_t* d_stuck_flags_;
    int64_t* d_pc_histories_;
    int64_t* d_flip_counts_;
    uint32_t* d_active_pages_;
    int64_t* d_saved_milestones_;
    uint64_t* d_seeds_;
    unsigned long long* d_max_steps_;
    uint64_t* d_new_seed_values_;
    // std::vector<uint8_t> seed_counter_; // Removed

    
    // Host buffers for transfer
    std::vector<uint8_t> h_stuck_flags_;
    std::vector<int32_t> h_pcs_;
    std::vector<int64_t> h_step_counts_;
    std::vector<int64_t> h_flip_counts_;
    std::vector<int64_t> h_saved_milestones_;
    // std::vector<uint8_t> h_seed_mems_; // Removed to save memory
    std::vector<uint64_t> h_seeds_;
    std::vector<uint64_t> h_seed_offsets_; // Track offset per instance for validation

    // Reset buffer
    std::vector<int32_t> indices_to_reset_;
    
    // CUDA Streams & Buffers for Optimization
    cudaStream_t stream0_, stream1_;
    
    // GPU side counters (2 slots for double buffering)
    int* d_reset_counts_;
    int* d_save_counts_;
    int32_t* d_reset_indices_buffer_; // Holds indices to reset
    int32_t* d_save_indices_buffer_;  // Holds indices to save
    int32_t* d_save_active_counts_buffer_; // Holds active pages for saved seeds
    int64_t* d_save_flip_counts_buffer_;   // Holds flip counts for saved seeds
    uint64_t* d_base_state_;          // Buffer for Weyl Base State (8KB)

    // Host side buffers for scan results
    int h_reset_counts_[2];
    int h_save_counts_[2];
    std::vector<int32_t> h_reset_indices_buffer_;
    std::vector<int32_t> h_save_indices_buffer_;
    std::vector<int32_t> h_save_active_counts_buffer_;
    std::vector<int64_t> h_save_flip_counts_buffer_;
    
    // Helper to process a stream batch
    void process_stream_batch(cudaStream_t stream, int stream_idx, int start_idx, int count);

    std::vector<uint8_t> temp_seeds_buffer_; // Smaller buffer for batch resets
    // int32_t* d_reset_indices_; // Removed, using d_reset_indices_buffer_
    std::vector<uint64_t> h_new_seed_values_;

    // Threading (Removed - Synchronous processing)
    // std::vector<std::thread> validator_threads_;
    // std::thread writer_thread_;
    
    // Queues (Removed)
    /*
    struct ValidationItem {
        uint64_t seed_offset;
        uint64_t initial_steps;
    };
    std::queue<ValidationItem> validation_queue_;
    std::mutex validation_mutex_;
    std::atomic<bool> validation_running_;
    */
    int reset_batch_limit_;
    bool has_checkpoint_seeds_;
    std::vector<uint8_t> checkpoint_seeds_;
    std::vector<int32_t> checkpoint_pcs_;
    std::vector<int64_t> checkpoint_step_counts_;
    std::vector<int64_t> checkpoint_saved_milestones_;
    // std::vector<uint8_t> checkpoint_seed_mems_; // Removed
    // bool has_checkpoint_seed_mems_; // Removed
    std::vector<uint64_t> checkpoint_seed_offsets_; // Added
    std::vector<uint64_t> checkpoint_pending_;
    
    // Dedicated Database
    Database db_;
    
    // IO Acceleration
    std::thread io_thread_;
    std::atomic<bool> io_running_;
    std::mutex io_mutex_;
    std::condition_variable io_cv_;
    std::queue<SolutionRecord> solutions_queue_;
    
    void io_loop();
};

#endif
