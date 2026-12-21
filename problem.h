#pragma once
#include <stdint.h>

// A batch of 4 x 16 inputs sharing one 16 x 8 linear layer.
// Small signed integers give exact answers with FP32 and int32 accumulators.
enum { ROWS = 4, IN = 16, OUT = 8 };

static inline int sample(uint32_t i) {
    i = i * 1664525u + 1013904223u;
    i ^= i >> 16;
    i *= 2246822519u;
    return (int)(i >> 28) - 8;
}

static inline int weight(unsigned k, unsigned j) {
    return sample(0x80000000u + k * OUT + j);
}

static inline int reference(unsigned row, unsigned j) {
    int sum = 0;
    for (unsigned k = 0; k < IN; k++)
        sum += sample(row * IN + k) * weight(k,j);
    return sum;
}
