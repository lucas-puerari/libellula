// Optional macOS benchmark adapter. Libellula passes the validated tensor range
// and row count per block. stdout carries elapsed ns and F32 rows per run.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>
#include <vector>
#include "matvec.metal"

using std::runtime_error;

static void read_exact(int fd, void *target, size_t bytes, uint64_t offset) {
    auto dst = static_cast<uchar *>(target);
    while (bytes) {
        ssize_t n = pread(fd, dst, bytes, offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw runtime_error("short or failed tensor read");
        dst += n;
        offset += n;
        bytes -= n;
    }
}

static const char *required(const char *key) {
    auto value = getenv(key);
    if (!value) throw runtime_error(key);
    return value;
}

struct Source {
    uint rows, cols, group;
    uint64_t codes, scales = 0, biases = 0;
    bool q4k;
    uint stride;
    int fd;

    Source() {
        std::istringstream in(required("LIBELLULA_LAYOUT"));
        std::string format;
        if (!(in >> format >> rows >> cols >> group >> codes) || !rows || !cols ||
            cols % 32 || cols > UINT32_MAX / 4 || rows > UINT32_MAX / 4)
            throw runtime_error("invalid layout");
        q4k = format == "Q4_K";
        if (format == "affine4") {
            if ((group != 32 && group != 64 && group != 128) || cols % group ||
                !(in >> scales >> biases)) throw runtime_error("invalid affine layout");
            stride = cols / 2 + cols / group * 4;
        } else {
            if (group || (!q4k && format != "Q4_0") || (q4k && cols % 256))
                throw runtime_error("invalid GGML layout");
            stride = cols / 32 * 18;
        }
        fd = open(required("LIBELLULA_MODEL"), O_RDONLY);
        if (fd < 0) throw runtime_error("cannot open weights");
    }
    ~Source() { close(fd); }

    void load(uchar *dst, Layout l) const {
        uint packed = group ? cols / 2 : stride;
        read_exact(fd, dst, l.rows * packed, codes + uint64_t(l.first) * packed);
        if (group) {
            uint step = cols / group * 2;
            uint64_t start = uint64_t(l.first) * step;
            dst += l.rows * packed;
            read_exact(fd, dst, l.rows * step, scales + start);
            read_exact(fd, dst + l.rows * step, l.rows * step, biases + start);
        }
    }
};

struct GPU {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;

    void prepare(const char *path) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw runtime_error("no Metal device visible to this process");
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:nil error:&err] : nil;
        id<MTLFunction> fn = [lib newFunctionWithName:@"packed_dot"];
        if (fn) pipeline = [dev newComputePipelineStateWithFunction:fn error:&err];
        queue = [dev newCommandQueue];
        if (!pipeline || !queue) {
            if (err) NSLog(@"%@", err);
            throw runtime_error("Metal pipeline initialization failed");
        }
        std::cerr << "Metal device " << dev.name.UTF8String << "\n";
    }

    id<MTLBuffer> buffer(size_t size) const {
        auto b = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) throw runtime_error("shared allocation failed");
        return b;
    }

    void dispatch(id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y, Layout l) const {
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!enc) throw runtime_error("Metal encoder unavailable");
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:w offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&l length:sizeof(l) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(l.rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"%@", cmd.error);
            throw runtime_error("Metal dispatch failed");
        }
    }
};

// CPU arithmetic check only. Never substitute it for a requested Metal run.
static void check_math(const uchar *w, const float *x, float *y, Layout l) {
    for (uint r = 0; r < l.rows; ++r) {
        float sum = 0;
        for (uint lane = 0; lane < 32; ++lane)
            sum += partial_dot(w, x, l, r, lane, 32);
        y[l.first + r] = sum;
    }
}

static void run(const char *shader, size_t capacity, size_t runs) {
    Source src;
    if (!capacity || capacity > src.rows || capacity > UINT32_MAX / src.stride ||
        !runs || runs > 200000) throw runtime_error("invalid block size or repeat count");
    bool check = std::string(shader) == "--check-math";
    GPU gpu{};
    if (!check) gpu.prepare(shader);
    std::vector<float> input(check ? src.cols : 0);
    auto x = check ? nil : gpu.buffer(src.cols * 4);
    int fd = open(required("LIBELLULA_INPUT"), O_RDONLY);
    if (fd < 0) throw runtime_error("cannot open input");
    read_exact(fd, check ? input.data() : x.contents, src.cols * 4, 0);
    close(fd);
    using namespace std::chrono;
    for (size_t i = 0; i < runs; ++i) @autoreleasepool {
        auto start = steady_clock::now();
        auto w = check ? nil : gpu.buffer(capacity * src.stride);
        auto y = check ? nil : gpu.buffer(src.rows * 4);
        std::vector<uchar> weights(check ? capacity * src.stride : 0);
        std::vector<float> output(check ? src.rows : 0);
        for (uint first = 0; first < src.rows; first += capacity) @autoreleasepool {
            Layout l{src.cols, first, std::min(uint(capacity), src.rows - first),
                     src.stride, src.group, src.q4k};
            src.load(check ? weights.data() : static_cast<uchar *>(w.contents), l);
            if (check) check_math(weights.data(), input.data(), output.data(), l);
            else gpu.dispatch(w, x, y, l);
        }
        uint64_t ns = duration_cast<nanoseconds>(steady_clock::now() - start).count();
        std::cout.write(reinterpret_cast<const char *>(&ns), sizeof(ns));
        std::cout.write(static_cast<const char *>(check ? output.data() : y.contents), src.rows * 4);
        if (!std::cout) throw runtime_error("output stream closed");
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 4) throw runtime_error("expected shader path, block rows and repeat count");
            run(argv[1], std::stoul(argv[2]), std::stoul(argv[3]));
        } catch (const std::exception &error) {
            std::cerr << "libellula-metal: " << error.what() << "\n";
            return 1;
        }
    }
    return 0;
}
