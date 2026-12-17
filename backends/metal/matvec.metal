// One SIMD group per row. The same packed arithmetic is compiled as C++
// in the offline test. Only Metal supplies the GPU execution and simd_sum.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <bit>
using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using half = _Float16;
#define device
#define as_type std::bit_cast
#endif

struct Layout {
    uint cols;
    uint first;
    uint rows;
    uint stride;
    uint group_size; // 0 for GGML
    uint superblock; // Q4_K
};

inline float read_half(device const uchar *p) {
    return float(as_type<half>(ushort(p[0] | (uint(p[1]) << 8))));
}

inline float read_bf16(device const uchar *p) {
    return as_type<float>((uint(p[0]) << 16) | (uint(p[1]) << 24));
}

inline float partial_dot(device const uchar *weights, device const float *x,
                         Layout layout, uint row, uint lane, uint width) {
    float sum = 0;
    uint pairs = layout.cols / 2;
    if (layout.group_size) {
        uint step = layout.cols / layout.group_size * 2;
        device const uchar *scales = weights + layout.rows * pairs + row * step;
        device const uchar *biases = scales + layout.rows * step;
        for (uint j = lane; j < pairs; j += width) {
            uint g = (2 * j / layout.group_size) * 2;
            uint code = weights[row * pairs + j];
            float s = read_bf16(scales + g);
            float b = read_bf16(biases + g);
            sum += (s * float(code & 15) + b) * x[2 * j]
                 + (s * float(code >> 4) + b) * x[2 * j + 1];
        }
    } else if (layout.superblock) {
        for (uint j = lane; j < layout.cols; j += width) {
            device const uchar *block = weights + row * layout.stride + j / 256 * 144;
            device const uchar *f = block + 4;
            uint g = j / 32 % 8;
            uint s = g < 4 ? f[g] & 63 : (f[g + 4] & 15) | ((f[g - 4] >> 6) << 4);
            uint m = g < 4 ? f[g + 4] & 63 : (f[g + 4] >> 4) | ((f[g] >> 6) << 4);
            uint code = block[16 + g / 2 * 32 + j % 32];
            float q = float((code >> (4 * (g % 2))) & 15);
            sum += (read_half(block) * float(s) * q - read_half(block + 2) * float(m)) * x[j];
        }
    } else {
        for (uint j = lane; j < pairs; j += width) {
            device const uchar *block = weights + row * layout.stride + j / 16 * 18;
            uint code = block[2 + j % 16];
            uint i = j / 16 * 32 + j % 16;
            sum += read_half(block) * ((float(code & 15) - 8) * x[i]
                                     + (float(code >> 4) - 8) * x[i + 16]);
        }
    }
    return sum;
}

#ifdef __METAL_VERSION__
kernel void packed_dot(device const uchar *weights [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant Layout &layout [[buffer(3)]],
                       uint3 pos [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint width [[threads_per_simdgroup]]) {
    float value = simd_sum(partial_dot(weights, x, layout, pos.x, lane, width));
    if (lane == 0) y[layout.first + pos.x] = value;
}
#else
#undef device
#undef as_type
#endif
