import struct
import os
import hashlib

# Configuration
WEYL_STATE_WORDS = 8192
MEM_SIZE = 65536
WEYL_BIN = r"e:\Meaningless\cuda_miner\weyl.bin"
SOLUTIONS_BIN = r"e:\Meaningless\cuda_miner\solutions.bin"

def load_weyl_state():
    if not os.path.exists(WEYL_BIN):
        raise FileNotFoundError(f"Could not find {WEYL_BIN}")
    
    with open(WEYL_BIN, "rb") as f:
        data = f.read()
        if len(data) != WEYL_STATE_WORDS * 8 * 2:
            raise ValueError("Invalid weyl.bin size")
        
        # Load as uint64 list
        initial_state = list(struct.unpack(f"<{WEYL_STATE_WORDS}Q", data[:WEYL_STATE_WORDS*8]))
        increment = list(struct.unpack(f"<{WEYL_STATE_WORDS}Q", data[WEYL_STATE_WORDS*8:]))
        return initial_state, increment

def compute_weyl_seed(base, inc, index):
    """
    Computes (base + inc * index) mod 2^65536
    Using Python's native arbitrary precision integers for simplicity and correctness.
    """
    # Convert list of uint64 to a single large integer
    base_int = 0
    for i, word in enumerate(base):
        base_int |= (word << (i * 64))
    
    inc_int = 0
    for i, word in enumerate(inc):
        inc_int |= (word << (i * 64))
    
    # Compute the Weyl value
    # index is 64-bit
    result_int = (base_int + inc_int * index) & ((1 << (WEYL_STATE_WORDS * 64)) - 1)
    
    # Convert back to bytes (64KB)
    return result_int.to_bytes(MEM_SIZE, 'little')

def read_addr(mem, start):
    val = 0
    for i in range(16):
        pos = (start + i) & 0xFFFF
        val = ((val << 1) | mem[pos]) & 0xFFFF
    return val

def run_vm(mem_bytes, max_steps=10000000):
    mem = bytearray(mem_bytes)
    pc = 0
    steps = 0
    flip_count = 0
    
    seen_states = {} # Store step number to detect period
    CHECK_INTERVAL = 1
    
    while steps < max_steps:
        if steps % CHECK_INTERVAL == 0:
            state_hash = hashlib.md5(bytes(mem) + struct.pack("<I", pc)).digest()
            if state_hash in seen_states:
                return "LOOP", steps, flip_count, steps - seen_states[state_hash]
            seen_states[state_hash] = steps
        
        try:
            opcode = mem[pc & 0xFFFF]
        except IndexError:
            return "ERROR", steps, flip_count, 0
        
        if opcode == 0: # FLIP_AND_JUMP
            p = read_addr(mem, pc + 1)
            a = read_addr(mem, pc + 17)
            b = read_addr(mem, pc + 33)
            
            old_val = mem[p]
            mem[p] = (1 - old_val) & 0xFF
            pc = a if old_val == 0 else b
            flip_count += 1
        else: # COPY_AND_JUMP
            s_addr = read_addr(mem, pc + 1)
            d_addr = read_addr(mem, pc + 17)
            a = read_addr(mem, pc + 33)
            b = read_addr(mem, pc + 49)
            
            mem[d_addr] = mem[s_addr] & 0xFF
            pc = a if mem[d_addr] == 0 else b
            
        steps += 1
        
    return "MAX_STEPS", steps, flip_count, 0

def validate_solutions():
    print(f"Loading Weyl state from {WEYL_BIN}...")
    base, inc = load_weyl_state()
    
    if not os.path.exists(SOLUTIONS_BIN):
        print(f"No solutions found at {SOLUTIONS_BIN}")
        return

    print(f"Validating seeds in {SOLUTIONS_BIN}...")
    
    record_size = 56
    
    with open(SOLUTIONS_BIN, "rb") as f:
        while True:
            chunk = f.read(record_size)
            if len(chunk) < record_size:
                break
                
            # Unpack struct
            # struct SolutionRecord {
            #     uint64_t seed_offset; // 0
            #     uint64_t steps;       // 8
            #     uint64_t timestamp;   // 16
            #     int32_t grade;        // 24
            #     int32_t active_pages; // 28
            #     int64_t flip_count;   // 32
            #     char category[16];    // 40
            # };
            seed_offset, reported_steps, timestamp, grade, active_pages, reported_flips, category_bytes = struct.unpack("<QQQiiq16s", chunk)
            
            category = category_bytes.decode('utf-8').strip('\x00')
            label = f"L{grade}"
            
            print(f"Testing Seed Offset: {seed_offset} (0x{seed_offset:X}), Grade: {label}, Reported Steps: {reported_steps}")
            
            initial_mem = compute_weyl_seed(base, inc, seed_offset)
            
            # Run with a slightly higher limit or the reported steps
            status, actual_steps, flip_count, period = run_vm(initial_mem, max_steps=min(reported_steps + 1000, 1000000))
            
            if status == "MAX_STEPS":
                print(f"  [OK] Validated. Reached {actual_steps} steps without looping.")
            elif status == "LOOP":
                print(f"  [FAIL] LOOP detected at step {actual_steps} with period {period}. Flip count: {flip_count}")
            else:
                print(f"  [ERROR] {status} at step {actual_steps}. Flip count: {flip_count}")

if __name__ == "__main__":
    try:
        validate_solutions()
    except Exception as e:
        print(f"Error: {e}")
