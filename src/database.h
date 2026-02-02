#ifndef DATABASE_H
#define DATABASE_H

#include <string>
#include <fstream>
#include <mutex>
#include <cstdint>
#include <iostream>
#include <filesystem>

struct SolutionRecord {
    uint64_t seed_offset;
    uint64_t steps;
    uint64_t timestamp; // Unix timestamp
    int32_t grade;      // 1=L1, 2=L2, 3=L3
    int32_t active_pages;
    int64_t flip_count;
    char category[16];  // "sparse", "medium", "dense"
};

class Database {
public:
    Database(const std::string& filename) : filename_(filename) {
        open();
    }

    ~Database() {
        if (ofs_.is_open()) {
            ofs_.close();
        }
    }

    void open() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!ofs_.is_open()) {
            // Append mode, binary
            ofs_.open(filename_, std::ios::binary | std::ios::app);
            if (!ofs_) {
                std::cerr << "Failed to open database file: " << filename_ << std::endl;
            }
        }
    }

    void write(const SolutionRecord& record) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ofs_.is_open()) {
            ofs_.write(reinterpret_cast<const char*>(&record), sizeof(SolutionRecord));
            ofs_.flush(); // Flush to ensure data safety, binary write is fast enough
        }
    }

    std::string get_path() const {
        return std::filesystem::absolute(filename_).string();
    }

private:
    std::string filename_;
    std::ofstream ofs_;
    std::mutex mutex_;
};

#endif // DATABASE_H
