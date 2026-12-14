// Run with scripts/check-patches.sh --cuda. Compare actual Qwen4 batch kernels to independent
// single-lane launches. The original state is never the scratch for the reference calculation.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include "flashnext_batch.cu"

using BF = __nv_bfloat16;
using Shape = fn_gdn::G<FLASHNEXT_NK, FLASHNEXT_NV>;
constexpr int NV = FLASHNEXT_NV, K = FLASHNEXT_NK * FLASHNEXT_DK, V = NV * FLASHNEXT_DV;
constexpr int PW = Shape::PW, C = Shape::C, History = (FLASHNEXT_TAPS - 1) * C;
constexpr int StateSize = V * FLASHNEXT_DK, Groups = V / 32;
static_assert(NV == 32 && K == 2048 && V == 4096 && FLASHNEXT_TAPS == 4);

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "GDN CUDA: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

// Managed test data are examined on the host only at synchronized scenario boundaries.
static void finish() {
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

template<class T> struct Buffer {
    T* p;
    int n;
    explicit Buffer(int count) : n(count) {
        check(cudaMallocManaged(&p, n * sizeof(T)));
        std::memset(p, 0xff, n * sizeof(T));  // NaNs: even two unwritten outputs fail same().
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(p)); }
    void seed(float scale = 1.f) {
        static unsigned value = 918273u;
        for (int i = 0; i < n; ++i) {
            value = value * 1664525u + 1013904223u;
            p[i] = (int(value >> 16) - 32768) * (scale / 32768.f);
        }
    }
};

static void mismatch(const char* field, int i) {
    std::fprintf(stderr, "GDN mismatch: %s at element %d\n", field, i);
    std::exit(1);
}

template<class T> static void same(const char* field, const T* a, const T* b, int n) {
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(float(a[i])) || std::memcmp(a + i, b + i, sizeof(T))) mismatch(field, i);
}

template<class T> static void untouched(const T* p, int n) {
    auto bytes = reinterpret_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n * sizeof(T); ++i)
        if (bytes[i] != 0xff) mismatch("inactive lane or guard overwritten", i / sizeof(T));
}

struct Weights {
    Buffer<BF> conv{C * FLASHNEXT_TAPS}, norm{FLASHNEXT_DV};
    Buffer<float> a{NV}, dt{NV};
    Weights() { conv.seed(.25f); norm.seed(); a.seed(.05f); dt.seed(.5f); }
};

struct State {
    Buffer<float> h{StateSize};
    Buffer<BF> hist{History};
    void seed() { h.seed(); hist.seed(); }
    void reset(const State& s) {
        std::copy_n(s.h.p, StateSize, h.p);
        std::copy_n(s.hist.p, History, hist.p);
    }
    void compare(const State& s) const {
        same("recurrence", h.p, s.h.p, StateSize);
        same("convolution history", hist.p, s.hist.p, History);
    }
};

struct Outputs {
    Buffer<float> ys, sums;
    Buffer<BF> gated;
    explicit Outputs(int n) : ys(n * V), sums(n * Groups), gated(n * V) {}
    void compare(int offset, const Outputs& ref, int ref_offset, int n) const {
        same("readout", ys.p + offset * V, ref.ys.p + ref_offset * V, n * V);
        same("gated", gated.p + offset * V, ref.gated.p + ref_offset * V, n * V);
        same("group sums", sums.p + offset * Groups, ref.sums.p + ref_offset * Groups, n * Groups);
    }
};

struct Scratch {
    Buffer<float> q, k, v, gb;
    explicit Scratch(int n) : q(n * K), k(n * K), v(n * V), gb(n * NV * 2) {}
};

static void shift(State& s, const BF* proj, int n) {
    fn_shift_window<<<C / 256, 256>>>(s.hist.p, proj, PW, n, FLASHNEXT_TAPS - 1, C);
    check(cudaGetLastError());
}

static void norm(const Weights& w, const BF* proj, Outputs& y, int offset, int n) {
    fn_gdn_norm<<<dim3(n, NV), 128>>>(y.ys.p + offset * V, proj, w.norm.p, 1e-6f,
                                      y.gated.p + offset * V, y.sums.p + offset * Groups);
    check(cudaGetLastError());
}

static void solo(const Weights& w, const BF* proj, int n, State& s, Outputs& y) {
    Scratch buf(n);
    fn_gdn_front<<<dim3(n, FLASHNEXT_NK + NV), 256>>>(proj, s.hist.p, w.conv.p, w.a.p, w.dt.p,
                                                      buf.q.p, buf.k.p, buf.v.p, buf.gb.p);
    check(cudaGetLastError());
    fn_gdn_rows<<<dim3(NV, FLASHNEXT_DV / 16), 128>>>(buf.q.p, buf.k.p, buf.v.p, buf.gb.p, s.h.p, n, y.ys.p);
    check(cudaGetLastError());
    norm(w, proj, y, 0, n);
    shift(s, proj, n);
    finish();
}

static void lanes(const Weights& w) {
    const int rows[] = {1, 17, 16, 31, 3, 48, 2, 7};
    const int slots[] = {8, 2, 14, 6, 10, 0, 12, 4};
    constexpr int N = sizeof(rows) / sizeof(rows[0]);
    int total = 0, width = 0;
    for (int n : rows) { total += n + 1; width = std::max(width, n); }
    State start[N], pool[2 * N], spare[N];
    Buffer<BF> proj(total * PW);
    proj.seed();
    Scratch buf(total);
    Outputs y(total);
    fn_lanes::Lanes batch{};
    batch.n = N;
    int offset = 0;
    for (int i = 0; i < N; ++i) {
        State& slot = pool[slots[i]];
        start[i].seed();
        slot.reset(start[i]);
        auto& l = batch.l[i];
        l.proj = proj.p + offset * PW;
        l.row0 = offset;
        l.rows = rows[i];
        l.conv = slot.hist.p;
        l.state = slot.h.p;
        l.state_out = i % 2 ? spare[i].h.p : nullptr;
        offset += l.rows + 1;  // one poison row after every lane
    }
    fn_gdn_lanes_front<<<dim3(width, FLASHNEXT_NK + NV, N), 256>>>(w.conv.p, w.a.p, w.dt.p,
                                                                    buf.q.p, buf.k.p, buf.v.p, buf.gb.p, 0, batch);
    check(cudaGetLastError());
    fn_gdn_lanes_chain<<<dim3(NV, FLASHNEXT_DV / 16, N), 128>>>(buf.q.p, buf.k.p, buf.v.p, buf.gb.p, y.ys.p, 0, 0, batch);
    check(cudaGetLastError());
    fn_gdn_lanes_shift<<<dim3(C / 256, N), 256>>>(batch);
    finish();
    for (int i = 0; i < N; ++i) {
        auto& l = batch.l[i];
        State ref;
        ref.reset(start[i]);
        Outputs expected(l.rows);
        solo(w, l.proj, l.rows, ref, expected);
        norm(w, l.proj, y, l.row0, l.rows);
        finish();
        y.compare(l.row0, expected, 0, l.rows);
        same("lane history", l.conv, ref.hist.p, History);
        same("lane state", l.state_out ? l.state_out : l.state, ref.h.p, StateSize);
        if (l.state_out) same("rollback source", l.state, start[i].h.p, StateSize);
        int gap = l.row0 + l.rows;
        untouched(buf.q.p + gap * K, K);
        untouched(buf.k.p + gap * K, K);
        untouched(buf.v.p + gap * V, V);
        untouched(buf.gb.p + gap * NV * 2, NV * 2);
        untouched(y.ys.p + gap * V, V);
        untouched(pool[2 * i + 1].h.p, StateSize);
        untouched(pool[2 * i + 1].hist.p, History);
    }
    std::puts("GDN: eight ragged lanes match solo; inactive slots, gaps and rollback sources unchanged");
}

static void rollback(const Weights& w) {
    constexpr int window = 5, suffix = 20, capacity = 32;
    Buffer<BF> proj((window + suffix) * PW), saved(window * PW), hist(History);
    proj.seed();
    State start, slot, prefix;
    start.seed();
    Buffer<unsigned> ctl(1);
    Buffer<float> log(capacity * (K + V + NV * 2)), q(suffix * K), end(StateSize);
    Outputs got(suffix), expected(suffix), discarded(window);
    auto run = [&](const BF* p, int n, int first, int pending, int threshold, Outputs& y) {
        *ctl.p = first | (pending << 16);
        // Let the production kernel write the ring's separate K, V and gate planes, including wraparound.
        fn_gdn_front_log<<<dim3(n, FLASHNEXT_NK + NV), 256>>>(p, slot.hist.p, w.conv.p, w.a.p, w.dt.p,
                                                              q.p, log.p, ctl.p, capacity);
        check(cudaGetLastError());
        fn_gdn_rows_late<<<dim3(NV, FLASHNEXT_DV / 16), 128>>>(q.p, log.p, ctl.p, capacity, threshold,
                                                                slot.h.p, end.p, n, y.ys.p);
        check(cudaGetLastError());
        norm(w, p, y, 0, n);
        shift(slot, p, n);
        finish();
    };
    for (int keep : {0, 2, window}) for (int threshold : {0, window}) for (int first : {0, capacity - 2}) {
        slot.reset(start);
        prefix.reset(start);
        fn_lanes::Lanes batch{};
        batch.n = 1;
        auto& lane = batch.l[0];
        lane.proj = proj.p; lane.conv = slot.hist.p; lane.rows = window;
        lane.keep_proj = saved.p; lane.keep_hist = hist.p;
        fn_gdn_lanes_keep<<<16, 256>>>(batch);
        finish();
        same("kept projection", saved.p, proj.p, window * PW);
        same("kept history", hist.p, start.hist.p, History);
        run(proj.p, window, first, 0, 0, discarded);
        same("uncommitted state", slot.h.p, start.h.p, StateSize);
        fn_roll::Jobs jobs{};
        jobs.n = 1;
        jobs.j[0] = {slot.hist.p, hist.p, saved.p, PW, FLASHNEXT_TAPS - 1, C};
        fn_late_roll<<<C / 256, 256>>>(jobs, keep);
        finish();
        if (keep) solo(w, proj.p, keep, prefix, discarded);
        same("rolled history", slot.hist.p, prefix.hist.p, History);
        const BF* next = proj.p + window * PW;
        run(next, suffix, first, keep, threshold, got);
        same("committed prefix only", slot.h.p, keep > threshold ? prefix.h.p : start.h.p, StateSize);
        solo(w, next, suffix, prefix, expected);
        got.compare(0, expected, 0, suffix);
        same("resumed state", end.p, prefix.h.p, StateSize);
        same("resumed history", slot.hist.p, prefix.hist.p, History);
    }
    std::puts("GDN: rejected, partly kept and accepted windows match clean reuse, including wrapped logs");
}

static void checkpoints(const Weights& w) {
    constexpr int n = 70;
    Buffer<BF> proj(n * PW);
    proj.seed();
    State start, ref, live;
    start.seed();
    ref.reset(start);
    Outputs full(n), marked(n);
    solo(w, proj.p, n, ref, full);
    Buffer<float> cuts[2] = {Buffer<float>(StateSize), Buffer<float>(StateSize)};
    auto fused = [&](int offset, State& state, float* dest, int a = 0, int b = 0) {
        const BF* p = proj.p + offset * PW;
        fn_gdn_fused<<<NV, gdn_fused::THREADS, gdn_fused::SMEM>>>(p, state.hist.p, w.conv.p, w.a.p, w.dt.p,
            state.h.p, dest, n - offset, w.norm.p, 1e-6f, marked.gated.p, marked.sums.p, marked.ys.p,
            a, cuts[0].p, b, cuts[1].p);
        check(cudaGetLastError());
        shift(state, p, n - offset);
        finish();
        marked.compare(0, full, offset, n - offset);
        same("fused end state", dest, ref.h.p, StateSize);
        same("fused end history", state.hist.p, ref.hist.p, History);
    };
    live.reset(start);
    fused(0, live, cuts[0].p);
    same("distinct destination kept source", live.h.p, start.h.p, StateSize);
    live.reset(start);
    fused(0, live, live.h.p, n, n + 1);
    same("end checkpoint", cuts[0].p, ref.h.p, StateSize);
    untouched(cuts[1].p, StateSize);
    constexpr int at[] = {23, 32};  // interior and edge of a 16-row producer batch
    live.reset(start);
    fused(0, live, live.h.p, at[0], at[1]);
    for (int i = 0; i < 2; ++i) {
        int cut = at[i];
        live.reset(start);
        solo(w, proj.p, cut, live, marked);
        same("in-pass checkpoint", cuts[i].p, live.h.p, StateSize);
        State resume;
        resume.reset(live);
        std::copy_n(cuts[i].p, StateSize, resume.h.p);
        fused(cut, resume, resume.h.p);
        std::copy_n(cuts[i].p, StateSize, live.h.p);
        solo(w, proj.p + cut * PW, n - cut, live, marked);
        live.compare(ref);
        marked.compare(0, full, cut, n - cut);
    }
    std::puts("GDN: in-place, separate and checkpoint-resumed passes match uninterrupted output and state");
}

int main() {
    check(cudaFuncSetAttribute(fn_gdn_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, gdn_fused::SMEM));
    Weights weights;
    lanes(weights);
    rollback(weights);
    checkpoints(weights);
}
