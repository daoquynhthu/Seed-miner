#include "miner.h"
#include "kernels.h"
#include <iostream>
#include <csignal>
#include <cstdlib>
#include <cuda_runtime.h>
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#endif

Miner* global_miner = nullptr;

void signal_handler(int signum) {
    if (global_miner) {
        std::cout << "\nSignal " << signum << " caught. Stopping..." << std::endl;
        global_miner->stop();
    }
}

#ifdef _WIN32
BOOL WINAPI ConsoleHandler(DWORD signal) {
    if (signal == CTRL_C_EVENT || signal == CTRL_CLOSE_EVENT || signal == CTRL_LOGOFF_EVENT || signal == CTRL_SHUTDOWN_EVENT) {
        if (global_miner) {
             std::cout << "\nWindows Control Event " << signal << " caught. Stopping..." << std::endl;
             global_miner->stop();
             // Give main thread time to save checkpoint
             // Windows kills process after 5-10 seconds for Close Event
             Sleep(10000); 
        }
        return TRUE;
    }
    return FALSE;
}
#endif

int main(int argc, char** argv) {
    std::cout << "Starting CUDA Chaotic VM Miner..." << std::endl;
    
    // Default config
    int num_instances = 65536;
    int mem_size = 65536;
    int steps_per_batch = 10000;
    
    if (argc > 1) {
        int v = std::atoi(argv[1]);
        if (v > 0) num_instances = v;
    }
    if (argc > 2) {
        int v = std::atoi(argv[2]);
        if (v > 0) mem_size = v;
    }
    if (argc > 3) {
        int v = std::atoi(argv[3]);
        if (v > 0) steps_per_batch = v;
    }
    if (mem_size != MEM_SIZE) {
        mem_size = MEM_SIZE;
    }

    size_t free_mem = 0;
    size_t total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
        size_t bytes_per_instance = 0;
        bytes_per_instance += static_cast<size_t>(mem_size);
        bytes_per_instance += sizeof(int32_t);
        bytes_per_instance += sizeof(int64_t);
        bytes_per_instance += sizeof(uint8_t);
        bytes_per_instance += static_cast<size_t>(HIST_SIZE) * sizeof(int32_t);
        bytes_per_instance += sizeof(int64_t);
        bytes_per_instance += static_cast<size_t>(PAGE_BITMAP_SIZE) * sizeof(uint32_t);
        bytes_per_instance += sizeof(int64_t);
        bytes_per_instance += sizeof(uint64_t);
        bytes_per_instance += sizeof(int32_t);

        size_t headroom = free_mem * 80 / 100;
        size_t max_instances = headroom / bytes_per_instance;
        if (max_instances < 1) max_instances = 1;
        if (static_cast<size_t>(num_instances) > max_instances) {
            num_instances = static_cast<int>(max_instances);
        }
    }
    
    std::cout << "Instances: " << num_instances << " | Mem: " << mem_size << " | StepsPerBatch: " << steps_per_batch << std::endl;
    
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
#ifdef _WIN32
    if (!SetConsoleCtrlHandler(ConsoleHandler, TRUE)) {
        std::cerr << "Error: Could not set control handler" << std::endl;
    }
#endif
    
    try {
        Miner miner(num_instances, mem_size, steps_per_batch);
        global_miner = &miner;
        miner.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
