// Compile twice, with and without -DVISION_TRIAL, against the patched zig/kernels/cuda source directory.
// Compare entire device outputs including bytes that masked rows and partial tiles must not write.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#ifdef VISION_TRIAL
#include "qwen_vision.cu"
#else
#include "flashnext_attn_staged.cu"
#endif

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template <typename T> struct Buffer {
    T* p;
    size_t size;
    explicit Buffer(size_t count) : size(count * sizeof(T)) {
        check(cudaMalloc(&p, size));
        check(cudaMemset(p, 0x5a, size));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void init(unsigned seed) {
        std::vector<T> host(size / sizeof(T));
        for (auto& x : host) {
            seed = seed * 1664525u + 1013904223u;
            x = __float2bfloat16_rn(static_cast<float>(static_cast<int>(seed >> 16) - 32768) / 32768.0f);
        }
        check(cudaMemcpy(p, host.data(), size, cudaMemcpyHostToDevice));
    }
    bool matches(const Buffer& other) {
        std::vector<unsigned char> a(size), b(size);
        check(cudaMemcpy(a.data(), p, size, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), other.p, size, cudaMemcpyDeviceToHost));
        return a == b;
    }
};

#ifdef VISION_TRIAL
static bool equal(int n, int start) {
    const int heads = 3, rows = start + n + 3;
    const size_t size = heads * rows * 72;
    Buffer<__nv_bfloat16> q(size), k(size), v(size), a(size), b(size);
    q.init(45); k.init(46); v.init(47);
    const dim3 grid((n+63)/64, heads);
    tf_qv_attention72<<<grid,64>>>(q.p,k.p,v.p,a.p,rows,heads,start,n,0.11785113f);
    check(cudaGetLastError());
    tf_qv_attention72_staged<<<grid,64>>>(q.p,k.p,v.p,b.p,rows,heads,start,n,0.11785113f);
    check(cudaGetLastError());
    return a.matches(b);
}
#else
static bool equal(int rows, int start) {
    const int blocks = (start+rows+3)/4, stride = blocks+7;
    Buffer<__nv_bfloat16> q(rows*4*128), k(blocks*128);
    Buffer<float> a(rows*stride), b(rows*stride);
    Buffer<int> pos(1);
    q.init(31); k.init(89);
    check(cudaMemcpy(pos.p,&start,sizeof(start),cudaMemcpyHostToDevice));
    qsa_tile::scores<8,4><<<dim3((rows+7)/8,(blocks+255)/256),256>>>(q.p,k.p,pos.p,a.p,stride,4,512,rows);
    check(cudaGetLastError());
    fn_qsa_scores_staged<<<dim3((rows+7)/8,(blocks+127)/128),128>>>(q.p,k.p,pos.p,b.p,stride,4,512,rows);
    check(cudaGetLastError());
    return a.matches(b);
}
#endif

int main() {
#ifdef VISION_TRIAL
    const int shapes[][2] = {{1,0}, {63,3}, {64,0}, {65,7}, {1999,11}, {4096,0}};
#else
    const int shapes[][2] = {{256,0}, {256,1801}, {257,2047}, {256,8191}, {251,65537}, {256,249600}};
#endif
    for (auto& shape : shapes) {
        if (!equal(shape[0], shape[1])) {
            std::fprintf(stderr, "different bytes: rows %d, offset %d\n", shape[0], shape[1]);
            return 1;
        }
    }
    std::puts("six shapes bit-identical");
}
