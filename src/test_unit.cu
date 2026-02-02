#include "miner.h"
#include "kernels.h"
#include <cassert>
#include <vector>
#include <cstdint>

int main() {
    std::vector<uint8_t> a;
    std::vector<uint8_t> b;
    std::vector<uint8_t> c;

    Miner::GenerateSeedMemory(123, MEM_SIZE, a);
    Miner::GenerateSeedMemory(123, MEM_SIZE, b);
    Miner::GenerateSeedMemory(124, MEM_SIZE, c);

    assert(a == b);
    assert(a != c);

    std::vector<uint8_t> mem(MEM_SIZE, 0);
    mem[0] = 0;
    mem[10] = 1;

    int32_t pc = 0;
    int64_t steps = 0;
    Miner::RunCpuVm(mem, pc, steps, 2);

    assert(steps == 2);
    assert(pc == 0);
    assert(mem[64] == 0);

    return 0;
}
