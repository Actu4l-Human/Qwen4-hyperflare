// Numerical regression for the W4A4 prompt experts (TF_FLASHNEXT_PROMPT_FP4_TC=2) of the patched nvfp4_experts_tile.cu:
// tf_nvfp4_quant_rows, tf_nvfp4_fp4_swiglu and tf_nvfp4_fp4_down_f32, the production kernels included from the patched
// source, against an independent CPU oracle built from the format definitions and the pinned packing
// (zig/src/cuda/experts.zig, Nvfp4Experts.packPart). Not a W4A16 comparison and not a copy of the device arithmetic.
//
// Build (export = the patched zig/kernels tree):
//   nvcc -std=c++17 -O3 -arch=sm_121a -I<export>/kernels/cuda model/tools/fp4_scales.cu -o fp4_scales
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <limits>
#include <random>
#include <vector>

#ifndef FP4_ORACLE_ONLY
#include <cuda_runtime.h>

#include "nvfp4_experts_tile.cu"
#endif

#ifndef FP4_ORACLE_ONLY
// ---------------------------------------------------------------- fail-closed CUDA plumbing
static void check(cudaError_t s, const char* what) {
    if (s != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(s));
        std::exit(2);
    }
}
#define CU(call) check((call), #call)

template <typename T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { CU(cudaMalloc(&p, n * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const std::vector<T>& v) {
        if (v.size() != n) { std::fprintf(stderr, "host buffer size mismatch\n"); std::exit(3); }
        CU(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
#endif

// ---------------------------------------------------------------- CPU oracle: the NVFP4 formats
// e2m1 magnitudes by code: 0, .5, 1, 1.5, 2, 3, 4, 6.
static float e2m1_value(uint32_t code) {
    static const float v[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (code & 8u) ? -v[code & 7u] : v[code & 7u];
}

// Nearest e2m1 to a finite |v| <= 6, ties (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5) to the even code (nvfp4q::e2m1's rule).
static uint32_t e2m1_code(float v) {
    const float a = std::fabs(v);
    uint32_t c;
    if (a <= 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a <= 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a <= 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a <= 5.0f) c = 6;
    else c = 7;
    return (v < 0.0f && c != 0) ? (c | 8u) : c;
}

static float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) >= 0x7f800000u) return x;  // inf and NaN: unchanged
    const uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);  // nearest, ties to even; a finite never overflows
    uint32_t out = rounded & 0xffff0000u;
    float r;
    std::memcpy(&r, &out, 4);
    return r;
}

static float bf16_of_bf16(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

// e4m3 (no inf, 448 max) of a finite non-negative value: nearest, ties to even, saturating (cvt.rn.satfinite.e4m3x2.f32).
static uint8_t e4m3_code(float x) {
    if (!(x > 0.f)) return 0;
    if (x >= 464.f) return 0x7e;  // 464 is halfway from 448 to the next (unrepresentable) value: saturates
    int e;
    std::frexp(x, &e);  // x = m * 2^e, m in [0.5, 1)
    if (e <= -6) {  // x < 2^-6: the subnormal grid of step 2^-9; 8 rounding up is the smallest normal, code 0x08
        return static_cast<uint8_t>(std::nearbyint(std::ldexp(x, 9)));  // exact (a power-of-two scale): ties to even
    }
    const float step = std::ldexp(1.f, e - 4);  // a normal's ulp
    const uint32_t q = static_cast<uint32_t>(std::nearbyint(x / step));  // x / step is exact (a power-of-two divisor): ties to even
    const int biased = e + 6 + (q == 16 ? 1 : 0);  // q 8..16: its low 3 bits the mantissa; 16 is a carry (mantissa 0)
    return biased > 15 ? static_cast<uint8_t>(0x7e) : static_cast<uint8_t>((biased << 3) | (q & 7u));  // a carry out of 448 saturates
}
static float e4m3_value(uint8_t c) {
    const int s = c >> 7, m = c & 7u, biased = (c >> 3) & 15u;
    if (biased == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();  // e4m3 has no infinity: 0x7f and 0xff are NaN
    const float v = biased == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.f + static_cast<float>(m) / 8.f, biased - 7);
    return s ? -v : v;
}

// ---------------------------------------------------------------- the pinned weight packing
// Nvfp4Experts.packPart (zig/src/cuda/experts.zig): blocks [n/32][k/32][parts][144] uint32; the word of (gq, t, j) holds
// input 16h + 4t + q of k32 group g at nibble 4 * (2h + q/2 + 4 * (q % 2)); the scale of (t, h, j, c) is byte
// ((t * 2 + h) * 4 + j) * 2 + c of the block's last 16.
static void pack_part(std::vector<uint32_t>& out, int parts, int part, const std::vector<uint8_t>& codes,
                      const std::vector<uint8_t>& scales, int n, int k) {
    const int kg = k / 32, words = 144;
    for (int cb = 0; cb < n / 32; ++cb)
        for (int g = 0; g < kg; ++g) {
            uint32_t* block = out.data() + ((static_cast<size_t>(cb) * kg + g) * parts + part) * words;
            for (int gq = 0; gq < 8; ++gq)
                for (int t = 0; t < 4; ++t)
                    for (int j = 0; j < 4; ++j) {
                        const int row = cb * 32 + j * 8 + gq;
                        uint32_t w = 0;
                        for (int h = 0; h < 2; ++h)
                            for (int q = 0; q < 4; ++q) {
                                const int input = g * 32 + h * 16 + t * 4 + q;
                                const uint8_t byte = codes[static_cast<size_t>(row) * (k / 2) + input / 2];
                                const uint32_t nib = (input & 1) == 0 ? byte & 0xFu : byte >> 4;
                                w |= nib << (4 * (2 * h + q / 2 + 4 * (q % 2)));
                            }
                        block[(gq * 4 + t) * 4 + j] = w;
                    }
            uint8_t* sc = reinterpret_cast<uint8_t*>(block + 128);
            for (int t = 0; t < 4; ++t)
                for (int h = 0; h < 2; ++h)
                    for (int j = 0; j < 4; ++j)
                        for (int c = 0; c < 2; ++c) {
                            const int row = cb * 32 + j * 8 + t * 2 + c;
                            sc[((t * 2 + h) * 4 + j) * 2 + c] = scales[static_cast<size_t>(row) * (k / 16) + g * 2 + h];
                        }
        }
}

// ---------------------------------------------------------------- the row quantizer's oracle
// tf_nvfp4_quant_rows, one row of bf16 inputs: rowfac = 1 / g with g = 2^floor(log2(2688 / amax)) (a zero row: 1); each
// 16-block's e4m3 scale of g * amax_b / 6, its values e2m1(x * g / sf8) in the kernel's logical word order (lphys), the
// two words then placed by the step layout of the kernel's comment. Inputs are the bf16 values, already fp32.
static void quant_row_oracle(const float* x, int K, size_t row, uint8_t* codes, uint8_t* scales, float* rowfac) {
    const int nb = K / 16;
    float amax = 0.f;
    for (int i = 0; i < K; ++i) amax = std::fmaxf(amax, std::fabs(x[i]));
    float g = 1.f;
    if (amax > 0.f && amax < 3.0e38f) {
        int ex;
        std::frexp(2688.f / amax, &ex);
        g = std::ldexp(1.f, ex - 1);
    }
    rowfac[row] = 1.f / g;  // indexed by `row`, as codes and scales below are
    uint8_t* crow = codes + row * (K / 2);
    for (int b = 0; b < nb; ++b) {
        float bm = 0.f;
        for (int i = 0; i < 16; ++i) bm = std::fmaxf(bm, std::fabs(x[b * 16 + i]));
        const uint8_t sf8 = e4m3_code(g * (bm * (1.0f / 6.0f)));
        const float sf = e4m3_value(sf8);
        const float mul = sf != 0.f ? g / sf : 0.f;
        uint32_t wd[2] = {0u, 0u};
        for (int l = 0; l < 16; ++l) {
            const int lp = (l & 12) | ((l & 1) << 1) | ((l >> 1) & 1);
            wd[l >> 3] |= e2m1_code(x[b * 16 + lp] * mul) << (4 * (l & 7));
        }
        const int bl = b & 3, cc = bl >> 1;
        uint8_t* dst = crow + (b >> 2) * 32;
        std::memcpy(dst + 8 * ((2 * bl) & 3) + 4 * cc, &wd[0], 4);
        std::memcpy(dst + 8 * ((2 * bl + 1) & 3) + 4 * cc, &wd[1], 4);
        scales[row * nb + b] = sf8;
    }
}

// experts.cuh's swiglu on bf16-rounded gate and up (limit <= 0: none), in double: silu(g) * u, rounded to bf16 at the end.
static float swiglu_oracle(double g, double u, float limit) {
    float gv = bf16_round(static_cast<float>(g)), uv = bf16_round(static_cast<float>(u));
    if (limit > 0.f) {
        gv = std::fmin(gv, limit);
        uv = std::fmin(std::fmax(uv, -limit), limit);
    }
    const double silu = static_cast<double>(gv) / (1.0 + std::exp(-static_cast<double>(gv)));
    return bf16_round(static_cast<float>(silu * static_cast<double>(uv)));
}

// ---------------------------------------------------------------- comparison
struct Report {
    size_t checks = 0, failures = 0;
};

// A scaled bound: |a - b| <= tol * (1 + |b|); a and b finite.
static bool close(float a, double b, double tol, double* rel) {
    const double d = std::fabs(static_cast<double>(a) - b), bound = tol * (1.0 + std::fabs(b));
    *rel = d / bound;
    return std::isfinite(a) && d <= bound;
}

static void expect(const char* what, bool ok, Report& rep) {
    ++rep.checks;
    if (!ok) {
        if (rep.failures < 12) std::fprintf(stderr, "FAIL %s\n", what);
        ++rep.failures;
    }
}

// ---------------------------------------------------------------- the model
// One check case: E experts of n x k weights (M parts each: gate and up for swiglu), items of routed members, each member
// a pair row (slots) or a plain row (slots 0), rows of x with stride; the outputs the kernels write.
struct Case {
    const char* name;
    int E, n, k, M;         // experts, output columns, inputs, weight parts (2 gate+up, 1 down)
    int slots;              // 0: a member is a row; else member / slots is the row
    int rows, ldx;          // x rows and stride (>= k)
    float limit;            // SwiGLU clamp, 0 none
    int grid;               // gridDim.x (strided units, several units a block)
    int unrouted;           // x rows (and member ids) at the end that no item routes: their outputs must stay untouched
    bool skip_all;          // the skip argument equals every item's expert: nothing is written
};

static uint16_t f2bf(float f) {  // nearest, ties to even
    const float r = bf16_round(f);
    uint32_t u;
    std::memcpy(&u, &r, 4);
    return static_cast<uint16_t>(u >> 16);
}

// The inputs and weights of a case, generated once, with the oracle's answers beside the device's.
struct Data {
    const Case& c;
    std::vector<uint16_t> x;                 // [rows][ldx] bf16
    std::vector<uint8_t> wcodes, wscales;    // [E * M][n][k/2], [E * M][n][k/16]
    std::vector<float> gs;                   // [E][M] global scales
    std::vector<int> items, members;         // [items][e, first, cnt], the routed member ids
    std::vector<uint32_t> packed;            // [E][NB][KG][M][144]: the tiles' W
    int counts;
    explicit Data(const Case& cs, std::mt19937& rng) : c(cs) {
        x.resize(static_cast<size_t>(c.rows) * c.ldx);
        // activations: a mix of magnitudes, some rows scaled far from 1 to move g and the block scales
        std::uniform_real_distribution<float> mag(-1.f, 1.f);
        std::uniform_int_distribution<int> pick(0, 9);
        for (size_t i = 0; i < x.size(); ++i) {
            const int p = pick(rng);
            float v = mag(rng);
            if (p == 0) v *= 1e-3f;
            if (p == 1) v *= 40.f;
            if (p == 2) v = 0.f;
            x[i] = f2bf(v);
        }
        const size_t nper = static_cast<size_t>(c.E) * c.M * c.n;
        wcodes.resize(nper * (c.k / 2));
        wscales.resize(nper * (c.k / 16));
        std::uniform_real_distribution<float> uni(0.f, 1.f);
        std::uniform_int_distribution<int> nib(0, 15);
        for (size_t i = 0; i < nper * (c.k / 2); ++i) wcodes[i] = static_cast<uint8_t>(nib(rng));
        for (size_t i = 0; i < nper * (c.k / 16); ++i) wscales[i] = e4m3_code(std::pow(2.f, -9.f + 18.f * uni(rng)));
        // unequal, asymmetric, not powers of two: a different multiplier per expert and part
        gs.resize(static_cast<size_t>(c.E) * c.M);
        for (int e = 0; e < c.E; ++e)
            for (int m = 0; m < c.M; ++m)
                gs[e * c.M + m] = (0.37f + 1.9f * uni(rng)) / (1.f + 3.f * static_cast<float>(m)) * (e % 3 == 1 ? 0.113f : 1.f) *
                                  (e % 5 == 2 ? 7.25f : 1.f);
        // routes: items with growing counts and tails 1..63 past 16, 32, 48 and 64
        const int nitems = 7;
        int next = 0;
        const int per[] = {1, 9, 16, 17, 33, 65, 100};
        for (int i = 0; i < nitems; ++i) {
            const int routed = c.rows - c.unrouted;
            if (next >= routed) break;
            const int cnt = std::min(per[i], routed - next);
            items.push_back(c.skip_all ? 0 : i % c.E);
            items.push_back(next);
            items.push_back(cnt);
            next += cnt;
        }
        counts = static_cast<int>(items.size()) / 3;
        // member ids are a shuffled subset of 0 .. rows - 1; with slots, x row id / slots
        members.resize(next);
        for (int i = 0; i < next; ++i) members[i] = i;
        std::shuffle(members.begin(), members.end(), rng);
        // the tiles' blocks, [E][NB][KG][M][144]: part m of expert e is its matrix (e * M + m)
        const size_t kg = c.k / 32, nb = c.n / 32, npk = static_cast<size_t>(c.n) * c.k;
        packed.resize(static_cast<size_t>(c.E) * nb * kg * c.M * 144);
        for (int e = 0; e < c.E; ++e)
            for (int m = 0; m < c.M; ++m) {
                const std::vector<uint8_t> mc(wcodes.begin() + (static_cast<size_t>(e) * c.M + m) * (npk / 2),
                                              wcodes.begin() + (static_cast<size_t>(e) * c.M + m + 1) * (npk / 2));
                const std::vector<uint8_t> ms(wscales.begin() + (static_cast<size_t>(e) * c.M + m) * (npk / 16),
                                              wscales.begin() + (static_cast<size_t>(e) * c.M + m + 1) * (npk / 16));
                std::vector<uint32_t> one(nb * kg * 144);
                pack_part(one, 1, 0, mc, ms, c.n, c.k);
                for (size_t b = 0; b < nb * kg; ++b)
                    for (int w = 0; w < 144; ++w) packed[((e * nb * kg + b) * c.M + m) * 144 + w] = one[b * 144 + w];
            }
    }
};

#ifndef FP4_ORACLE_ONLY
// The tiles' dynamic shared bytes (experts_tile.zig's Tile.fp4_shared): S stages of 64 rows x 32 B codes, 64 x 4 B scales
// and 4 warp pairs x the staged weights.
static constexpr int kSharedSwiglu = 3 * (2048 + 256 + 4 * 2 * 2 * 576);
static constexpr int kSharedDown = 4 * (2048 + 256 + 4 * 2 * 576);

// Runs the three production kernels on the case's data and returns (codes, scales, rowfac, swiglu out, down out).
// `scales` replaces the global scales (the control); null: the case's own.
static void run_device(const Data& d, const float* scales, std::vector<uint8_t>& codes, std::vector<uint8_t>& xscales,
                       std::vector<float>& rowfac, std::vector<uint16_t>& up, std::vector<float>& down) {
    const Case& c = d.c;
    Dev<uint16_t> dx(c.rows * c.ldx);
    Dev<uint8_t> dcodes(static_cast<size_t>(c.rows) * (c.k / 2)), dscales(static_cast<size_t>(c.rows) * (c.k / 16));
    Dev<float> drowfac(c.rows);
    Dev<uint32_t> dw(d.packed.size());
    Dev<float> dgs(d.gs.size());
    Dev<int> ditems(d.items.size()), dcounts(1), dmembers(d.members.size());
    dx.put(d.x);
    dw.put(d.packed);
    dgs.put(scales ? std::vector<float>(scales, scales + d.gs.size()) : d.gs);
    ditems.put(d.items);
    dcounts.put(std::vector<int>{d.counts});
    dmembers.put(d.members);
    const size_t orows = static_cast<size_t>(c.rows) * c.n;  // a row per member id, routed or not
    Dev<uint16_t> dup(orows);
    Dev<float> ddown(orows);
    // a poison the kernels must overwrite exactly on the routed rows' columns, and nowhere else
    CU(cudaMemset(dup.p, 0xA5, dup.n * 2));
    CU(cudaMemset(ddown.p, 0xA5, ddown.n * 4));
    tf_nvfp4_quant_rows<<<(c.rows + 7) / 8, 256>>>(reinterpret_cast<const __nv_bfloat16*>(dx.p), c.ldx, c.rows, c.k, dcodes.p, dscales.p, drowfac.p);
    CU(cudaGetLastError());
    const int grid = c.grid > 0 ? c.grid : static_cast<int>(d.counts * ((c.n / 32 + 3) / 4));
    int skip = -1;
    if (c.skip_all) skip = d.items[0];
    if (c.M == 2)
        tf_nvfp4_fp4_swiglu<<<grid, 256, kSharedSwiglu>>>(dcodes.p, dscales.p, drowfac.p, c.slots, c.k, reinterpret_cast<const uint4*>(dw.p), dgs.p,
                                                          c.n / 32, ditems.p, dcounts.p, dmembers.p, dup.p, c.n, c.limit, skip);
    else
        tf_nvfp4_fp4_down_f32<<<grid, 256, kSharedDown>>>(dcodes.p, dscales.p, drowfac.p, c.slots, c.k, reinterpret_cast<const uint4*>(dw.p), dgs.p,
                                                          c.n / 32, ditems.p, dcounts.p, dmembers.p, ddown.p, c.n, 0.f, skip);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    codes = dcodes.get();
    xscales = dscales.get();
    rowfac = drowfac.get();
    if (c.M == 2)
        up = dup.get();
    else
        down = ddown.get();
}
#endif


// Compares the device's quantized rows with the oracle, exactly: codes, e4m3 scales and row factors are integers or
// powers of two, so any difference is a defect.
static void check_quant(const Data& d, const std::vector<uint8_t>& codes, const std::vector<uint8_t>& xscales, const std::vector<float>& rowfac, Report& rep) {
    const Case& c = d.c;
    std::vector<float> xf(static_cast<size_t>(c.rows) * c.k);
    for (int r = 0; r < c.rows; ++r)
        for (int i = 0; i < c.k; ++i) xf[r * c.k + i] = bf16_of_bf16(d.x[r * c.ldx + i]);
    std::vector<uint8_t> ocodes(codes.size()), oscales(xscales.size());
    std::vector<float> orowfac(rowfac.size(), std::numeric_limits<float>::quiet_NaN());  // a slot the oracle never writes cannot compare equal
    for (int r = 0; r < c.rows; ++r) quant_row_oracle(xf.data() + static_cast<size_t>(r) * c.k, c.k, r, ocodes.data(), oscales.data(), orowfac.data());
    size_t bad = 0;
    for (size_t i = 0; i < codes.size(); ++i) bad += codes[i] != ocodes[i];
    for (size_t i = 0; i < xscales.size(); ++i) bad += xscales[i] != oscales[i];
    for (size_t i = 0; i < rowfac.size(); ++i) bad += rowfac[i] != orowfac[i];
    expect("quant_rows: codes, scales, rowfac bit-exact", bad == 0, rep);
    // Name every class of difference with its row, so a silent count never has to be chased down by hand.
    size_t shown = 0;
    for (size_t i = 0; i < rowfac.size() && shown < 4; ++i)
        if (rowfac[i] != orowfac[i]) {
            std::fprintf(stderr, "  rowfac row %zu: device %.9g oracle %.9g\n", i, rowfac[i], orowfac[i]);
            ++shown;
        }
    for (size_t i = 0; i < xscales.size() && shown < 8; ++i)
        if (xscales[i] != oscales[i]) {
            std::fprintf(stderr, "  scale row %zu block %zu: device %02x oracle %02x\n", i / (c.k / 16), i % (c.k / 16), xscales[i], oscales[i]);
            ++shown;
        }
    for (size_t i = 0; i < codes.size() && shown < 12; ++i)
        if (codes[i] != ocodes[i]) {
            std::fprintf(stderr, "  code byte %zu (row %zu): device %02x oracle %02x\n", i, i / (c.k / 2), codes[i], ocodes[i]);
            ++shown;
        }
}

// The quantized row `r` of a member's x row as the format's e2m1 values in logical order.
static void row_values(const std::vector<uint8_t>& codes, int k, size_t r, float* vals) {
    for (int b = 0; b < k / 16; ++b) {
        const int bl = b & 3, cc = bl >> 1;
        const uint8_t* src = codes.data() + r * (k / 2) + (b >> 2) * 32;
        uint32_t wd[2];
        std::memcpy(&wd[0], src + 8 * ((2 * bl) & 3) + 4 * cc, 4);
        std::memcpy(&wd[1], src + 8 * ((2 * bl + 1) & 3) + 4 * cc, 4);
        for (int l = 0; l < 16; ++l) {
            const int lp = (l & 12) | ((l & 1) << 1) | ((l >> 1) & 1);
            vals[b * 16 + lp] = e2m1_value((wd[l >> 3] >> (4 * (l & 7))) & 0xFu);
        }
    }
}

// One member's oracle: `sums[r]` = sum over the 16-blocks of sf_w * sf_x * sum(e2m1 w * e2m1 x) in double and `bmax[r]`
// the largest |sf_w * sf_x| of its blocks (the accumulation bound's scale), for matrix (e, part).
static void member_sums(const Data& d, int e, int part, const float* xv, const uint8_t* xscale, std::vector<double>& sums, std::vector<double>& bmax) {
    const Case& c = d.c;
    const int k = c.k, nb = k / 16;
    const size_t base = (static_cast<size_t>(e) * c.M + part) * c.n;
    const uint8_t* wc = d.wcodes.data() + base * (k / 2);
    const uint8_t* ws = d.wscales.data() + base * nb;
    sums.assign(c.n, 0.0);
    bmax.assign(c.n, 0.0);
    for (int r = 0; r < c.n; ++r) {
        double a = 0, m = 0;
        for (int b = 0; b < nb; ++b) {
            const double sw = e4m3_value(ws[static_cast<size_t>(r) * nb + b]), sx = e4m3_value(xscale[b]);
            double s = 0;
            for (int q = 0; q < 16; ++q) {
                const uint8_t byte = wc[static_cast<size_t>(r) * (k / 2) + b * 8 + q / 2];
                const uint32_t code = (q & 1) == 0 ? byte & 0xFu : byte >> 4;
                s += static_cast<double>(e2m1_value(code)) * static_cast<double>(xv[b * 16 + q]);
            }
            a += sw * sx * s;
            m = std::max(m, std::fabs(sw * sx));
        }
        sums[r] = a;
        bmax[r] = m;
    }
}

// A SwiGLU output is bf16 (one ulp, 2^-8 relative) of silu(g) * u with g and u themselves rounded to bf16. The device's
// fp32 sums may sit on the other side of g's or u's bf16 midpoint from the oracle's doubles: that moves the output by
// one ulp too, so two bf16 ulp bound the result, plus the inputs' accumulation bounds (the caller adds them).
static double swiglu_tol() { return 2.0 / 256.0 + 2e-6; }

// The accumulation bound of one output: the device's fp32 sum of nb terms each at most bmax * 36 loses at most
// nb * eps * |term| a step at the worst, and each of the two scale multiplies (global, row factor) one more eps.
static double accum_tol(int nb, double bmax, double result, double gs, double f) {
    const double term = bmax * 36.0 * std::fabs(gs) * std::fabs(f);
    return (static_cast<double>(nb) * 5.9604644775390625e-8 * term + 2 * 5.9604644775390625e-8 * std::fabs(result)) / (std::fabs(result) + 1e-12);
}

// Compares every routed member's outputs with the oracle, and proves nothing else was written (the poison stays).
// `gs` is what the device was given (the control's swapped scales when proving the bounds bite). Returns the worst
// ratio of the difference to its bound over all outputs (so the control's failure can be reported with it).
static double check_products(const Data& d, const std::vector<uint8_t>& codes, const std::vector<uint8_t>& xscales, const std::vector<float>& rowfac,
                             const std::vector<float>& gs, const std::vector<uint16_t>& up, const std::vector<float>& down, const char* tag, Report& rep,
                             bool count_failures) {
    const Case& c = d.c;
    const int nb = c.k / 16;
    const size_t orows = up.empty() ? down.size() / c.n : up.size() / c.n;
    std::vector<char> written(orows, 0);
    double worst = 0;
    size_t bad = 0, total = 0;
    for (int it = 0; it < d.counts && !c.skip_all; ++it) {
        const int e = d.items[3 * it], first = d.items[3 * it + 1], cnt = d.items[3 * it + 2];
        for (int i = 0; i < cnt; ++i) {
            const int pr = d.members[first + i];
            const size_t sx = c.slots ? static_cast<size_t>(pr) / c.slots : static_cast<size_t>(pr);
            const float f = rowfac[sx];
            std::vector<float> xv(c.k);
            row_values(codes, c.k, sx, xv.data());
            written[pr] = 1;
            std::vector<double> gate, up_s, gm, um;
            if (c.M == 2) {
                member_sums(d, e, 0, xv.data(), xscales.data() + sx * nb, gate, gm);
                member_sums(d, e, 1, xv.data(), xscales.data() + sx * nb, up_s, um);
                for (int r = 0; r < c.n; ++r) {
                    const double g = gate[r] * gs[e * 2] * f, u = up_s[r] * gs[e * 2 + 1] * f;
                    const float want = swiglu_oracle(g, u, c.limit);
                    const float got = bf16_of_bf16(up[static_cast<size_t>(pr) * c.n + r]);
                    // SwiGLU's gate and up are rounded to bf16 before the activation: bound the inputs' rounding too
                    const double in_tol = std::max(accum_tol(nb, gm[r], g, gs[e * 2], f), accum_tol(nb, um[r], u, gs[e * 2 + 1], f));
                    double rel = 0;
                    const bool ok = close(got, want, swiglu_tol() + in_tol, &rel);
                    worst = std::max(worst, rel);
                    ++total;
                    if (!ok) {
                        ++bad;
                        if (bad <= 4 && count_failures)
                            std::fprintf(stderr, "  %s member %d col %d: device %.6g oracle %.6g (g %g u %g)\n", tag, pr, r, static_cast<double>(got), want, g, u);
                    }
                }
            } else {
                member_sums(d, e, 0, xv.data(), xscales.data() + sx * nb, gate, gm);
                for (int r = 0; r < c.n; ++r) {
                    const double want = gate[r] * gs[e] * f;
                    const float got = down[static_cast<size_t>(pr) * c.n + r];
                    double rel = 0;
                    const bool ok = close(got, want, accum_tol(nb, gm[r], want, gs[e], f) + 1e-6, &rel);
                    worst = std::max(worst, rel);
                    ++total;
                    if (!ok) {
                        ++bad;
                        if (bad <= 4 && count_failures)
                            std::fprintf(stderr, "  %s member %d col %d: device %.9g oracle %.9g\n", tag, pr, r, static_cast<double>(got), want);
                    }
                }
            }
        }
    }
    // rows no item routed: the poison must be untouched
    size_t touched = 0;
    for (size_t r = 0; r < orows; ++r) {
        if (written[r]) continue;
        for (int j = 0; j < c.n; ++j) {
            if (c.M == 2)
                touched += up[r * c.n + j] != 0xA5A5;
            else {
                uint32_t bits;
                std::memcpy(&bits, &down[r * c.n + j], 4);
                touched += bits != 0xA5A5A5A5u;
            }
        }
    }
    if (count_failures) {
        expect(tag, bad == 0, rep);
        expect("unrouted rows untouched", touched == 0, rep);
        std::fprintf(stderr, "  %s: %zu outputs, %zu outside the bound, worst ratio to bound %.3f; %zu unrouted outputs touched\n", tag, total, bad, worst, touched);
    }
    return worst;
}

#ifndef FP4_ORACLE_ONLY
// One case end to end: the device's three kernels, the exact quantizer check, the products against the oracle, then the
// control: the same products with every expert's global scales replaced by expert 0's must leave the bounds.
static void run_case(const Case& c, std::mt19937& rng, Report& rep) {
    Data d(c, rng);
    std::vector<uint8_t> codes, xscales;
    std::vector<float> rowfac, down;
    std::vector<uint16_t> up;
    run_device(d, nullptr, codes, xscales, rowfac, up, down);
    std::fprintf(stderr, "%s: %d experts, n %d, k %d, %d rows, %d items\n", c.name, c.E, c.n, c.k, c.rows, d.counts);
    check_quant(d, codes, xscales, rowfac, rep);
    const double good = check_products(d, codes, xscales, rowfac, d.gs, up, down, c.name, rep, true);
    if (c.skip_all || c.E < 2) return;
    // The control can only bite where a routed member uses an expert other than 0: giving expert 0 its own scales
    // back changes nothing, so such a case cannot show that the bounds detect a shared scale.
    bool other_expert = false;
    for (int it = 0; it < d.counts; ++it) other_expert = other_expert || (d.items[3 * it + 2] > 0 && d.items[3 * it] != 0);
    if (!other_expert) {
        std::fprintf(stderr, "  %s: control not applicable (every routed member uses expert 0)\n", c.name);
        return;
    }
    // the control: a swapped (shared) scale: expert e's scales replaced by expert 0's; the quantizer and weights unchanged
    std::vector<float> swapped(d.gs.size());
    for (int e = 0; e < c.E; ++e)
        for (int m = 0; m < c.M; ++m) swapped[e * c.M + m] = d.gs[m];
    std::vector<uint8_t> ccodes, cxs;
    std::vector<float> crowfac, cdown;
    std::vector<uint16_t> cup;
    run_device(d, swapped.data(), ccodes, cxs, crowfac, cup, cdown);
    const double bad_ratio = check_products(d, ccodes, cxs, crowfac, d.gs, cup, cdown, c.name, rep, false);
    char msg[160];
    std::snprintf(msg, sizeof msg, "%s: control (every expert given expert 0's scales) fails the oracle bound", c.name);
    expect(msg, bad_ratio > 1.0 + good, rep);
    std::fprintf(stderr, "  %s: control worst ratio to bound %.3f (the true scales: %.3f)\n", c.name, bad_ratio, good);
}

#ifndef FP4_ORACLE_ONLY
int main() {
    int devices = 0;
    CU(cudaGetDeviceCount(&devices));
    if (devices < 1) {
        std::fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    cudaDeviceProp prop{};
    CU(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1) {  // sm_121 (GB10): the block-scaled FP4 mma the kernels trap without
        std::fprintf(stderr, "this check needs an sm_121 device, found sm_%d%d\n", prop.major, prop.minor);
        return 2;
    }
    std::mt19937 rng(20261214u);
    Report rep;
    // SwiGLU gate/up: members are pairs (slots 9: a pair is 9 x rows, like the pass's pair rows), tails at every RT
    run_case({"swiglu pairs", 3, 64, 128, 2, 9, 7 * 9 + 5, 160, 0.f, 0, 0, false}, rng, rep);
    run_case({"swiglu pairs, 1 column block", 2, 32, 192, 2, 9, 200, 192, 0.f, 0, 0, false}, rng, rep);
    run_case({"swiglu pairs, clamped, strided grid, unrouted rows", 4, 96, 64, 2, 9, 3 * 9 + 4, 64, 0.741f, 2, 4, false}, rng, rep);
    run_case({"swiglu rows, k 320", 3, 64, 320, 2, 0, 150, 352, 0.f, 0, 0, false}, rng, rep);
    // down, fp32 sums: slots 0 (a pair is one row), tails past 16, 32, 48
    run_case({"down f32", 3, 128, 64, 1, 0, 7 * 9 + 5, 64, 0.f, 0, 0, false}, rng, rep);
    run_case({"down f32, strided grid", 4, 96, 128, 1, 0, 3 * 9, 128, 0.f, 3, 0, false}, rng, rep);
    run_case({"down f32, unrouted rows", 2, 64, 192, 1, 0, 50, 192, 0.f, 0, 9, false}, rng, rep);
    run_case({"down f32, one item of 1", 2, 64, 64, 1, 0, 1, 64, 0.f, 0, 0, false}, rng, rep);
    // skip: every item's expert is skipped, so no output may be written
    run_case({"down f32, all skipped", 2, 64, 64, 1, 0, 40, 64, 0.f, 0, 0, true}, rng, rep);
    std::fprintf(stderr, "%zu checks, %zu failures\n", rep.checks, rep.failures);
    std::printf("%s\n", rep.failures ? "FAIL" : "ok");
    return rep.failures ? 1 : 0;
}
#endif
#endif
