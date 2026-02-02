#ifndef SHA512_H
#define SHA512_H

#include <string>
#include <vector>
#include <cstdint>

class SHA512 {
public:
    static void hash(const void* data, size_t len, uint8_t* digest);
};

#endif
