// QSA selector invariance: the same score row selects the same blocks whether it is alone in a launch or
// embedded among other rows of a batch. Compares the production fn_qsa_select, fn_qsa_select_lanes and
// fn_qsa_select_cl (flashnext_batch.cu) against an independent sorted CPU oracle, byte for byte over
// the whole ids row (emitted id order, the tail, and the padding the kernel must not touch), nkr and spr.
//
// This is the kernel-level witness, separate from any API overlap: every paired run below is two launches
// of the same compiled kernel on the same device scores, so a difference can only come from the kernel's
// dependence on its batch neighbours (grid shape, row index, other rows' scores or positions).
//
// Build (a compile needs no GPU), against the patched zig/kernels/cuda directory, with the Qwen4 image's flags:
//   E=<engine>/zig/kernels/cuda
//   nvcc -std=c++17 -O3 --fmad=false -arch=sm_121 -DFLASHNEXT_NV=32 -I"$E" model/tools/qsa_invariance.cu -o work/qsa_invariance
// --fmad=false is flashnext_batch's production flag (build/cuda_kernels.zig: no FMA contraction); -DFLASHNEXT_NV=32
// is the Qwen4-35B-A3B shape image (flashnext_batch_qwen4). The selector reads none of the shape macros and does
// integer radix work over the score bits, so the plain Flash Next image (-DFLASHNEXT_NV=48 or none) must give the
// same results; building that too and comparing is a cheap extra witness. -arch=sm_121a also compiles.
//
// Run on a GB10 (sm_121). Exit codes: 0 pass, 1 a mismatch or a non-invariant row, 2 a CUDA or environment
// failure, including a device that cannot launch clusters for fn_qsa_select_cl: that is refused, never skipped.
//   work/qsa_invariance --self-check   # host only, no GPU: the comparator and the oracle against a second method
//   work/qsa_invariance                # the GPU run

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "flashnext_batch.cu"

// ---- fail-closed CUDA and driver checks ---------------------------------------------------------------------------

static void fail(const char* what) {
    std::fprintf(stderr, "qsa_invariance: %s\n", what);
    std::exit(2);
}

static void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "qsa_invariance: %s: %s\n", what, cudaGetErrorString(status));
        std::exit(2);
    }
}

static void check_launch(const char* what) {
    check(cudaGetLastError(), what);
    check(cudaDeviceSynchronize(), what);  // the launch is not a witness until it has completed
}

template <typename T>
struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) { check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc"); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void fill(const T& value) {
        std::vector<T> host(n, value);
        check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    void put(const std::vector<T>& host) {
        if (host.size() != n) fail("internal: host vector size");
        check(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
    std::vector<T> get() const {
        std::vector<T> host(n);
        check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        return host;
    }
};

// ---- the oracle: an order-preserving key over the float bits, then a full sort -----------------------------------
// Independent of the kernel: no radix passes, histograms, scans or ballots. The key is the same total order
// attention._select states (larger floats first, ties by lower block), written as a plain comparison.

static uint32_t key(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

struct Row {
    int pos0;                      // the row's position: its end is pos0 + 1 tokens
    std::vector<float> scores;     // nb entries; only the first `complete` are live, the rest are padding
};

struct Expect {
    std::vector<int> ids;          // idw entries: the emitted ids, then the poison the kernel must leave in place
    int nkr, spr, pos0;
};

static constexpr int kTop = 512, kRatio = 4, kIdw = kTop * kRatio + kRatio;  // index_idw = 2052
static constexpr int kLaneSlots = 32;  // fn_qsa_select_lanes: MAX, the per-lane words LI[0, 4*32) before the row positions
// Rows with more complete blocks than this (the 131072-token and near-window fixtures) are embedded in
// batches of up to 16 instead of 64, to bound the run's time; every kernel still sees each fixture alone and
// embedded at the first, middle and last slot.
static constexpr int kWideBlocks = 16384;

// The poison in a row's ids before the launch: a value no correct selection never emits, different a row, so
// a kernel that writes into the padding, or into another row's ids, changes bytes the oracle pins exactly.
static int id_poison(int r, int i) { return static_cast<int>(0x5a000000u ^ (static_cast<unsigned>(r) << 12) ^ static_cast<unsigned>(i)); }

static Expect oracle(const Row& row, int nb, int idw, int r = 0) {
    Expect e;
    for (int i = 0; i < idw; ++i) e.ids.push_back(id_poison(r, i));
    const int end = row.pos0 + 1, complete = end / kRatio;
    e.pos0 = row.pos0;
    if (complete <= kTop) {        // dense: nothing is selected, the row reads all its keys
        e.nkr = end;
        e.spr = 0;
        return e;
    }
    std::vector<uint32_t> keys(static_cast<size_t>(complete));
    for (int b = 0; b < complete; ++b) keys[b] = key(row.scores[b]);
    // the kTop-th and (kTop+1)-th largest keys bound the selection; with a full sort the cut is unambiguous
    std::vector<uint32_t> sorted(keys);
    std::sort(sorted.begin(), sorted.end(), std::greater<uint32_t>());
    const uint32_t cut = sorted[kTop - 1];
    const int above = static_cast<int>(std::count_if(keys.begin(), keys.end(), [&](uint32_t k) { return k > cut; }));
    int take = kTop - above;       // the first `take` keys equal to the cut, in block order
    int at = 0;
    for (int b = 0; b < complete && at < kTop; ++b) {
        const bool chosen = keys[b] > cut || (keys[b] == cut && take > 0);
        if (!chosen) continue;
        if (keys[b] == cut) --take;
        for (int j = 0; j < kRatio; ++j) e.ids[at * kRatio + j] = b * kRatio + j;
        ++at;
    }
    if (at != kTop || take != 0) fail("internal: oracle did not select exactly top");
    for (int j = complete * kRatio; j < end; ++j) e.ids[kTop * kRatio + (j - complete * kRatio)] = j;
    e.nkr = kTop * kRatio + (end - complete * kRatio);
    e.spr = 1;
    return e;
}

// ---- fixtures ------------------------------------------------------------------------------------------------------
// Each fixture is one score row. Its `nb` is the score stride the batch will use; padding past `complete`
// is poisoned with values that would outrank every live score, so a kernel reading past `complete` selects
// them and differs from the oracle.

struct Fixture {
    const char* name;
    int tokens;        // pos0 + 1
    int nb;
    std::vector<float> scores;
};

// The largest batch a row is embedded in (consecutive rows, so the last row sits up to kMaxRows - 1 tokens
// further and needs its complete blocks inside nb too).
static constexpr int kMaxRows = 64;

static Fixture make(const char* name, int tokens, int nb, void (*gen)(std::vector<float>&, int)) {
    nb = std::max(nb, (tokens + kMaxRows) / kRatio + 1);  // room for the row's blocks and its batch neighbours'
    Fixture f{name, tokens, nb, std::vector<float>(static_cast<size_t>(nb))};
    const int complete = tokens / kRatio;
    gen(f.scores, complete);
    // poison: the padding outranks every live block and sits at blocks a correct kernel never reads
    for (int b = complete; b < nb; ++b) f.scores[b] = 1e30f;
    return f;
}

static uint32_t lcg(uint32_t& s) { return s = s * 1664525u + 1013904223u; }

// Exactly 511 blocks strictly higher than the cut, and two blocks equal to it: block 511 and the last block.
// The 512th place is a tie decided purely by block order: the lower-indexed one must be chosen and the other
// dropped. On a long row the two ties are far apart, in different warps, different U*blockDim = 8192 steps
// and, for the cluster kernel, different slices.
static void gen_tie_far(std::vector<float>& s, int complete) {
    const int a = 511, b = complete - 1;
    for (int i = 0; i < complete; ++i) s[i] = (i < 511) ? 1.0f + static_cast<float>(i) : -1.0f;
    s[a] = 0.5f;
    s[b] = 0.5f;
}

// Many ties at the cut, spread across the whole row: the cut value is shared by every block at or past 511,
// so `need` of them are taken strictly in block order across warps, steps and cluster slices.
static void gen_tie_many(std::vector<float>& s, int complete) {
    for (int i = 0; i < complete; ++i) s[i] = (i < 511) ? 1.0f : 0.5f;
}

static void gen_all_equal(std::vector<float>& s, int complete) {
    for (int i = 0; i < complete; ++i) s[i] = -0.0f;  // a signed zero: the key transform's other branch
}

// A permutation of 0..complete-1 as distinct integers: no ties anywhere, and the picks are scattered over the
// row rather than a prefix, so the emitted order (block order, not rank order) is unambiguous and non-trivial.
static void gen_ranked(std::vector<float>& s, int complete) {
    for (int i = 0; i < complete; ++i) s[i] = static_cast<float>(i);
    uint32_t seed = 0x9e3779b9u;
    for (int i = complete - 1; i > 0; --i) {  // Fisher-Yates: every block a distinct score, scattered
        lcg(seed);
        std::swap(s[i], s[seed % static_cast<uint32_t>(i + 1)]);
    }
}

// Fine-grained scores with accidental ties, mixed signs: a typical row.
static void gen_random(std::vector<float>& s, int complete) {
    uint32_t seed = 0x2545f491u;
    for (int i = 0; i < complete; ++i) s[i] = static_cast<float>(static_cast<int>(lcg(seed) >> 8 & 0xffff)) * (1.0f / 65536.0f) - 0.5f;
}

// ---- one launch of each kernel over a batch -----------------------------------------------------------------------

struct Outputs {
    Buffer<int> ids, nkr, spr;
    Outputs(size_t rows, int idw) : ids(rows * idw), nkr(rows), spr(rows) {}
    // Before a launch: every id is its row's poison, which the kernel must overwrite exactly where it emits
    // and leave everywhere else; nkr and spr are garbage it must overwrite for every row.
    void seed(int idw) {
        std::vector<int> host(ids.n);
        for (size_t i = 0; i < ids.n; ++i) host[i] = id_poison(static_cast<int>(i / idw), static_cast<int>(i % idw));
        ids.put(host);
        nkr.fill(0x7badbad);
        spr.fill(0x7badbad);
    }
};

// A batch: `rows` rows, each with its own position, sharing one score buffer of stride nb and one ids buffer.
// pos0 is the pass's position table: one int (16 bytes) a block at [4*b] for fn_qsa_select, then the lanes'
// per-row positions at [4*kLaneSlots + i] for fn_qsa_select_lanes. The same buffer serves both launches.
struct Batch {
    int rows, nb, idw;
    Buffer<float> sc;
    Buffer<int> pos0;  // 4*kLaneSlots + rows ints: the position table LI
    size_t pos0_n;     // its int count
    Outputs out;
    explicit Batch(int rows_, int nb_, int idw_ = kIdw)
        : rows(rows_), nb(nb_), idw(idw_), sc(static_cast<size_t>(rows_) * nb_), pos0(4 * kLaneSlots + rows_),
          pos0_n(4 * kLaneSlots + rows_), out(rows_, idw_) {}
};

static void launch_select(const Batch& b) {
    fn_qsa_select<<<b.rows, 1024>>>(b.sc.p, b.pos0.p, b.out.ids.p, b.out.nkr.p, b.out.spr.p, b.nb, b.idw, kTop, kRatio);
    check_launch("fn_qsa_select");
}

// Row b reads its position as LI[LI[4*32 + b]] (an offset into LI), then adds b, as fn_qsa_select_body does.
static void launch_select_lanes(const Batch& b) {
    // the table must hold every row's offset entry, and every entry must point inside it
    if (b.rows > kLaneSlots) fail("internal: fn_qsa_select_lanes takes at most 32 rows");
    const std::vector<int> li = b.pos0.get();
    for (int r = 0; r < b.rows; ++r) {
        const long off = li[4 * kLaneSlots + r];
        if (off < 0 || off >= static_cast<long>(b.pos0_n)) {
            std::fprintf(stderr, "qsa_invariance: internal: LI[4*32+%d] = %ld is outside the %zu-int table\n", r, off, b.pos0_n);
            std::exit(2);
        }
    }
    fn_qsa_select_lanes<<<b.rows, 1024>>>(b.sc.p, b.pos0.p, b.out.ids.p, b.out.nkr.p, b.out.spr.p, b.nb, b.idw, kTop, kRatio);
    check_launch("fn_qsa_select_lanes");
}

// A cluster of `cl` CTAs a row: grid {cl, rows}, cluster {cl, 1, 1}; each CTA handles one slice of the row.
static void launch_select_cl(const Batch& b, int cl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(cl, b.rows, 1);
    cfg.blockDim = dim3(1024, 1, 1);
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {static_cast<unsigned>(cl), 1, 1};
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    check(cudaLaunchKernelEx(&cfg, fn_qsa_select_cl, b.sc.p, b.pos0.p, b.out.ids.p, b.out.nkr.p, b.out.spr.p,
                             b.nb, b.idw, kTop, kRatio),
          "cudaLaunchKernelEx(fn_qsa_select_cl)");
    check_launch("fn_qsa_select_cl");
}

// ---- comparison ----------------------------------------------------------------------------------------------------

struct Mismatch {
    std::string what;
    Mismatch(const char* w) : what(w) {}
};

static void compare_row(const Expect& e, const std::vector<int>& ids, int nkr, int spr, int r, int idw, const char* tag,
                        const char* fixture, const char* where = "embedded") {
    if (nkr != e.nkr || spr != e.spr) {
        std::fprintf(stderr, "MISMATCH %s [%s] %s row %d (pos0 %d, end %d): nkr/spr got %d/%d want %d/%d\n", tag, fixture, where, r,
                     e.pos0, e.pos0 + 1, nkr, spr, e.nkr, e.spr);
        throw Mismatch("nkr/spr");
    }
    const int* got = ids.data() + static_cast<size_t>(r) * idw;
    int first = -1;
    for (int i = 0; i < idw; ++i) {
        if (got[i] != e.ids[i]) {
            if (first < 0) first = i;
        }
    }
    if (first >= 0) {
        const bool padding = first >= e.nkr;
        std::fprintf(stderr, "MISMATCH %s [%s] row %d: ids differ from %d (%s): got %d want %d\n", tag, fixture, r, first,
                     padding ? "untouched padding" : "emitted order or tail", got[first], e.ids[first]);
        throw Mismatch("ids");
    }
}

// ---- the paired witness --------------------------------------------------------------------------------------------
// Run `fixture` alone (a one-row batch, row 0), then inside a batch of `rows` rows at slot `slot`, and require
// the embedded row's emitted ids, nkr and spr to equal the alone row's, and its untouched padding to stay its
// own poison. The other rows are real rows with their own positions and scores (so the batch differs in grid
// shape, in this row's index, and in what its neighbours read), never copies of the fixture.

struct Alone {
    std::vector<int> ids;
    int nkr, spr;
};

template <typename Launch>
static Alone run_alone(const Fixture& f, Launch launch) {
    Batch b(1, f.nb);
    b.sc.put(f.scores);
    // pos0[0] is the row's position for every kernel; lane 0's offset entry LI[4*32] points at it
    std::vector<int> pos(4 * kLaneSlots + 1, 0);
    pos[0] = f.tokens - 1;
    pos[4 * kLaneSlots] = 0;
    b.pos0.put(pos);
    b.out.seed(b.idw);
    launch(b);
    Alone a;
    a.ids = b.out.ids.get();
    a.nkr = b.out.nkr.get()[0];
    a.spr = b.out.spr.get()[0];
    return a;
}

// The batch around the fixture. fn_qsa_select reads ONE position, pos0[0], and takes row r's end as pos0 + r + 1:
// a batch is consecutive prompt rows. So with the fixture at `slot`, the base is f.tokens - 1 - slot and every
// neighbour's position follows from its index. The neighbours' scores are their own (deterministic, with a
// different pattern per row), so the batch differs in grid shape, in the fixture's row index, and in what the
// other rows read. For a fixture near the transition the batch then holds both dense and sparse rows.
//
// fn_qsa_select_lanes instead takes, per row b, LI[4*32 + b] as an OFFSET into LI: the body reads
// LI[LI[4*32 + b]] as row b's position and adds b, as production's stage() lays a shared round out (lane l's
// position at pos[4*l]). So LI[4*32 + r] = 4*r here, and row r's end is LI[4*r] + r + 1: the consecutive one,
// or with `spread` an independent one a lane, as a decode round's lanes have.
static int spread_end(int r, int slot, int nb, int tokens, int end_shared);

static void fill_batch(Batch& b, const Fixture& f, int slot, bool spread) {
    if (spread && b.rows > kLaneSlots) fail("internal: fn_qsa_select_lanes takes at most 32 rows");
    std::vector<float> sc(static_cast<size_t>(b.rows) * b.nb);
    std::vector<int> pos(4 * kLaneSlots + b.rows, 0);
    const int base = f.tokens - 1 - slot;  // fn_qsa_select's pos0[0]: row r's end is base + r + 1
    for (int r = 0; r < b.rows; ++r) {
        // The row's end (its token count) under each kernel: the shared layout gives every kernel base + r + 1;
        // `spread` gives fn_qsa_select_lanes a different end a lane, and leaves fn_qsa_select's as it was.
        const int end_shared = base + r + 1;
        const int end_lanes = spread ? spread_end(r, slot, b.nb, f.tokens, end_shared) : end_shared;
        if (r == slot) {
            if (end_shared != f.tokens || end_lanes != f.tokens) fail("internal: the fixture's end moved with its slot");
            std::memcpy(&sc[static_cast<size_t>(r) * b.nb], f.scores.data(), f.scores.size() * sizeof(float));
        } else {
            // the row's live scores must cover the larger end either kernel reads
            const int complete = (std::max(end_shared, end_lanes) + kRatio - 1) / kRatio;
            if (end_shared < 1 || complete > b.nb) {
                std::fprintf(stderr, "internal: %s, a neighbour of slot %d in %d rows: end %d, nb %d\n", f.name, slot, b.rows,
                             std::max(end_shared, end_lanes), b.nb);
                fail("a batch neighbour's complete blocks exceed nb (or its end is not positive)");
            }
            uint32_t seed = 0x12345u + static_cast<uint32_t>(r) * 2654435761u;
            for (int i = 0; i < b.nb; ++i)
                sc[static_cast<size_t>(r) * b.nb + i] =
                    (i < complete) ? static_cast<float>(static_cast<int>(lcg(seed) >> 8) - (1 << 23)) * (1.0f / (1 << 23)) : 1e30f;
        }
        // Both kernels add r: a position word holds end - r - 1. fn_qsa_select reads pos0[0] for every row;
        // fn_qsa_select_lanes reads LI[LI[4*32 + r]] with r < 32, so lane r's word is LI[4*r] and its entry 4*r.
        if (r < kLaneSlots) {
            pos[4 * r] = end_lanes - r - 1;
            pos[4 * kLaneSlots + r] = 4 * r;
        }
    }
    // fn_qsa_select's one position. It is also lane 0's word, so row 0's end under fn_qsa_select_lanes is
    // base + 1 in both layouts (spread_end keeps it so).
    pos[0] = base;
    b.sc.put(sc);
    b.pos0.put(pos);
}

// How the launched kernel finds row r's end: kPosShared (fn_qsa_select, fn_qsa_select_cl) is pos0[0] + r + 1;
// kPosPerRow (fn_qsa_select_lanes) is LI[LI[4*32 + r]] + r + 1, a position per lane that `spread` makes
// independent of r.
enum PosRule { kPosShared, kPosPerRow };

template <typename Launch>
static void witness(const Fixture& f, int rows, int slot, Launch launch, const char* tag, int& checks,
                    PosRule rule = kPosShared, bool spread = false) {
    const Row row{f.tokens - 1, f.scores};
    const Expect e = oracle(row, f.nb, kIdw, slot);  // the embedded row's expectation, with its row's poison
    const Alone alone = run_alone(f, launch);
    compare_row(oracle(row, f.nb, kIdw, 0), alone.ids, alone.nkr, alone.spr, 0, kIdw, tag, f.name, "alone");
    Batch b(rows, f.nb);
    fill_batch(b, f, slot, spread);
    b.out.seed(b.idw);
    launch(b);
    const std::vector<int> ids = b.out.ids.get(), nkr = b.out.nkr.get(), spr = b.out.spr.get();
    // 1. the oracle on the embedded row: emitted ids, tail, and its own untouched poison in the padding
    compare_row(e, ids, nkr[slot], spr[slot], slot, kIdw, tag, f.name);
    // 2. byte identity with the alone run over everything the kernel emits: the direct invariance witness. A
    //    sparse row emits its nkr ids (the picks, then the tail); a dense row emits none, so only nkr and spr
    //    carry its result, and every id stays that row's own poison (pinned by the oracle for each run).
    const size_t emitted = spr[slot] ? static_cast<size_t>(nkr[slot]) : 0;
    if (alone.nkr != nkr[slot] || alone.spr != spr[slot] ||
        std::memcmp(alone.ids.data(), ids.data() + static_cast<size_t>(slot) * kIdw, emitted * sizeof(int)) != 0) {
        std::fprintf(stderr, "NOT INVARIANT %s [%s]: row alone differs from the same row in a batch of %d at slot %d\n", tag,
                     f.name, rows, slot);
        throw Mismatch("invariance");
    }
    // 3. every other row matches its own oracle too: the batch is real work, and a kernel that writes into the
    //    wrong row's ids corrupts a neighbour rather than the fixture. A row's end is the one the launched kernel
    //    reads: fn_qsa_select and fn_qsa_select_cl take pos0[0] + r + 1; fn_qsa_select_lanes LI[LI[4*32 + r]] + r + 1.
    const std::vector<float> sc = b.sc.get();
    const std::vector<int> pos = b.pos0.get();
    for (int r = 0; r < b.rows; ++r) {
        if (r == slot) continue;
        const int at = rule == kPosPerRow ? pos[pos[4 * kLaneSlots + r]] + r : pos[0] + r;  // the position: end - 1
        Row row{at, std::vector<float>(sc.begin() + static_cast<size_t>(r) * b.nb, sc.begin() + static_cast<size_t>(r + 1) * b.nb)};
        compare_row(oracle(row, b.nb, kIdw, r), ids, nkr[r], spr[r], r, kIdw, tag, f.name, "neighbour");
    }
    ++checks;
}

// A lanes round's ends: each lane at its own end, independent of its row index, so a kernel that took
// pos0[0] + r + 1 here would differ. The fixture's end stays f.tokens, row 0's word is the shared pos0[0]
// (fill_batch writes both), and every end is inside the row's scores.
static int spread_end(int r, int slot, int nb, int tokens, int end_shared) {
    if (r == slot) return tokens;  // the fixture's end never moves
    if (r == 0) return end_shared;   // row 0's word is pos0[0], which fn_qsa_select needs as the shared base
    const int lo = 1, hi = nb * kRatio;  // a token count inside the row's scores
    uint32_t seed = 0xabcdefu + static_cast<uint32_t>(r) * 2246822519u;
    lcg(seed);
    return lo + static_cast<int>(seed % static_cast<uint32_t>(hi - lo));
}

// ---- self-check: the comparator and the oracle must be able to fail ------------------------------------------------
// A regression program that cannot detect a broken kernel proves nothing. Each case below breaks one thing a
// real selector bug would break, and must be reported.

static void cross_check_fixtures();

static void self_check() {
    int caught = 0;
    Expect good;
    good.ids = {0, 1, 2, 3, id_poison(0, 4)};
    good.nkr = 4;
    good.spr = 1;
    good.pos0 = 3;  // 4 tokens, 2 complete blocks at top = 2 would be this row's shape; the comparator only reads pos0 to report
    const std::vector<int> ids = good.ids;
    try { compare_row(good, ids, 4, 1, 0, 5, "self", "clean", "clean"); } catch (const Mismatch&) {
        std::fprintf(stderr, "self-check: the comparator rejects a correct row\n");
        std::exit(2);
    }
    std::vector<int> bad = ids;
    bad[4] = 99;  // a byte in the padding past nkr, which the kernel must leave untouched
    try { compare_row(good, bad, 4, 1, 0, 5, "self", "padding"); } catch (const Mismatch&) { ++caught; }
    // the emitted order
    bad = ids; std::swap(bad[0], bad[1]);
    try { compare_row(good, bad, 4, 1, 0, 5, "self", "order"); } catch (const Mismatch&) { ++caught; }
    // the tail
    bad = ids; bad[3] = 7;
    try { compare_row(good, bad, 4, 1, 0, 5, "self", "tail"); } catch (const Mismatch&) { ++caught; }
    // nkr and spr
    try { compare_row(good, ids, 3, 1, 0, 5, "self", "nkr", "corrupted"); } catch (const Mismatch&) { ++caught; }
    try { compare_row(good, ids, 4, 0, 0, 5, "self", "spr", "corrupted"); } catch (const Mismatch&) { ++caught; }
    // The oracle, on a row small enough to verify by hand: 513 complete blocks, where block 512 scores 9,
    // block 0 scores 5, and blocks 1..511 all score 1. The top 512 are block 512, block 0 and the first 510 of
    // the ties (blocks 1..510); block 511 is dropped. Emitted in block order: 0, 1, ..., 510, 512, then the tail.
    {
        std::vector<float> s(514, 1.0f);
        s[0] = 5.0f;
        s[512] = 9.0f;
        s[513] = 1e30f;  // padding poison
        const Expect e = oracle(Row{2054, s}, 514, kIdw);  // pos0 2054: end 2055, 513 complete blocks, a 3-token tail
        // the picks in block order: block 0 at pick 0, blocks 1..510 at picks 1..510, block 512 at pick 511
        bool ok = e.spr == 1 && e.nkr == 512 * 4 + 3;
        ok = ok && e.ids[0] == 0 && e.ids[1 * 4] == 4 && e.ids[510 * 4] == 510 * 4 && e.ids[511 * 4] == 512 * 4;
        ok = ok && e.ids[2048] == 2052 && e.ids[2049] == 2053 && e.ids[2050] == 2054;  // the tail after the 512 picks
        for (int i = 2051; i < kIdw; ++i) ok = ok && e.ids[i] == id_poison(0, i);  // the padding is never written
        // block 511 (the last tie, past `need`) is not emitted
        ok = ok && std::find(e.ids.begin(), e.ids.begin() + 2048, 511 * 4) == e.ids.begin() + 2048;
        if (!ok) { std::fprintf(stderr, "self-check: oracle tie order wrong\n"); std::exit(2); }
        // a dense row selects nothing and keeps every id untouched: pos0 2050 is 2051 tokens, 512 complete blocks
        const Expect d = oracle(Row{2050, std::vector<float>(514, 1.0f)}, 514, kIdw);
        bool dense_ok = d.spr == 0 && d.nkr == 2051;
        for (int i = 0; i < kIdw; ++i) dense_ok = dense_ok && d.ids[i] == id_poison(0, i);  // every id untouched
        if (!dense_ok) { std::fprintf(stderr, "self-check: dense oracle wrong\n"); std::exit(2); }
    }
    if (caught != 5) { std::fprintf(stderr, "self-check: comparator caught %d of 5 corruptions\n", caught); std::exit(2); }
    std::printf("self-check: a correct row passes; order, tail, padding, nkr and spr corruption are each rejected; "
                "oracle tie order and dense row verified\n");
    cross_check_fixtures();
}

static std::vector<Fixture> all_fixtures();

// The oracle against a second, deliberately naive method on every fixture the GPU run will use: for each block
// count how many blocks outrank it (a higher key, or the same key at a lower index) and keep the blocks whose
// count is below top, in block order. O(n^2) on 65k blocks, so this is host-only self-check work.
static void cross_check_fixtures() {
    for (const Fixture& f : all_fixtures()) {
        const int end = f.tokens, complete = end / kRatio;
        const Expect e = oracle(Row{f.tokens - 1, f.scores}, f.nb, kIdw, 3);  // an arbitrary row: its poison is row 3's
        Expect b;
        for (int i = 0; i < kIdw; ++i) b.ids.push_back(id_poison(3, i));
        b.nkr = end;
        b.spr = 0;
        b.pos0 = f.tokens - 1;
        if (complete > kTop) {
            int at = 0;
            for (int i = 0; i < complete; ++i) {
                int better = 0;
                for (int j = 0; j < complete && better < kTop; ++j)
                    if (key(f.scores[j]) > key(f.scores[i]) || (key(f.scores[j]) == key(f.scores[i]) && j < i)) ++better;
                if (better >= kTop) continue;
                for (int j = 0; j < kRatio; ++j) b.ids[at * kRatio + j] = i * kRatio + j;
                ++at;
            }
            for (int j = complete * kRatio; j < end; ++j) b.ids[kTop * kRatio + (j - complete * kRatio)] = j;
            b.nkr = kTop * kRatio + (end - complete * kRatio);
            b.spr = 1;
        }
        if (b.nkr != e.nkr || b.spr != e.spr || b.ids != e.ids) {
            std::fprintf(stderr, "self-check: oracle disagrees with the quadratic outranker on %s\n", f.name);
            std::exit(2);
        }
        // and the fixture is what its name claims: the live scores stop exactly at `complete`
        for (int i = complete; i < f.nb; ++i) {
            if (f.scores[i] != 1e30f) { std::fprintf(stderr, "self-check: %s padding not poisoned at %d\n", f.name, i); std::exit(2); }
        }
    }
    std::printf("self-check: oracle agrees with a quadratic outranker on all %zu fixtures\n", all_fixtures().size());
}

// ---- the fixtures -------------------------------------------------------------------------------------------------

// Every row the GPU run selects. nb is the score stride of the batch: at least the row's complete blocks, with
// poisoned padding after them (make()) that a correct kernel never reads or writes.
static std::vector<Fixture> all_fixtures() {
    std::vector<Fixture> fixtures;
    // The dense/sparse transition: 2051 tokens (512 complete blocks) is the last dense row, since the kernel
    // selects only when complete > top; 2052 tokens (513 blocks) is the first sparse one.
    fixtures.push_back(make("transition-2051-dense", 2051, 2064, gen_random));   // 512 complete + tail 3: dense, ids untouched
    fixtures.push_back(make("transition-2052-sparse", 2052, 2064, gen_random));  // 513 complete, no tail: the first sparse row
    // The 3/4 boundary: every tail length 0..3 of a sparse row just past the transition.
    fixtures.push_back(make("tail-1", 2053, 2064, gen_ranked));
    fixtures.push_back(make("tail-2", 2054, 2064, gen_ranked));
    fixtures.push_back(make("tail-3", 2055, 2064, gen_ranked));
    // Ties. `tie-far` holds exactly 511 higher blocks and two equal ones far apart: the earlier must win.
    fixtures.push_back(make("tie-far-513", 2052, 2064, gen_tie_far));
    fixtures.push_back(make("tie-far-8k", 32768, 32776, gen_tie_far));           // the ties sit in different 8192 steps and slices
    fixtures.push_back(make("tie-far-131k", 131072, 32776, gen_tie_far));
    fixtures.push_back(make("tie-many", 8196, 8204, gen_tie_many));              // 1537 blocks at the cut, the first one taken
    fixtures.push_back(make("all-equal", 4096, 4104, gen_all_equal));            // 1024 equal blocks: the first 512 in block order
    fixtures.push_back(make("ranked-distinct", 8192, 8200, gen_ranked));         // scattered distinct ranks, no ties
    fixtures.push_back(make("random", 10000, 10008, gen_random));
    // Complete blocks around 2^15: the kernel's `steps`, scan and histogram loops change shape here.
    fixtures.push_back(make("blocks-32767", 32767 * 4, 32768 + 8, gen_ranked));
    fixtures.push_back(make("blocks-32768", 32768 * 4, 32768 + 8, gen_ranked));
    fixtures.push_back(make("blocks-32769", 32769 * 4, 32776, gen_random));
    // 131072 tokens: 32768 complete blocks exactly, and near the 262144 window: 65536 complete blocks.
    fixtures.push_back(make("tokens-131072", 131072, 32776, gen_random));
    fixtures.push_back(make("near-256k", 262140, 65544, gen_ranked));
    fixtures.push_back(make("window-262144", 262144, 65544, gen_random));
    return fixtures;
}

static void cross_check_fixtures();

// ---- main ----------------------------------------------------------------------------------------------------------

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-check") == 0) { self_check(); return 0; }
        std::fprintf(stderr, "usage: %s [--self-check]\n", argv[0]);
        return 2;
    }

    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) { std::fprintf(stderr, "qsa_invariance: no CUDA device: %s\n", cudaGetErrorString(err)); return 2; }
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    const int sm = prop.major * 10 + prop.minor;
    std::printf("device %s sm_%d\n", prop.name, sm);
    // fn_qsa_select_cl is compiled for sm_90+ only (it traps below); a device without clusters cannot run the
    // whole program, so refuse rather than report a partial pass.
    int cluster_ok = 0;
    check(cudaDeviceGetAttribute(&cluster_ok, cudaDevAttrClusterLaunch, device), "cudaDeviceGetAttribute");
    if (prop.major < 9 || !cluster_ok) {
        std::fprintf(stderr, "qsa_invariance: fn_qsa_select_cl needs cluster launch (sm_90+); this device is sm_%d with "
                             "cluster launch %s. Refusing to pass without the cluster kernel.\n",
                     sm, cluster_ok ? "reported" : "absent");
        return 2;
    }

    const std::vector<Fixture> fixtures = all_fixtures();
    int checks = 0;
    try {
        // Each kernel: the row alone, then embedded at the first, middle and last slot of batches whose sizes
        // straddle the 3/4 row boundary (a 4-row launch is one att_rows block; 3 and 5 are its neighbours) and
        // larger. Wide rows take batches of up to 16 to bound the time.
        const auto slots_of = [](int rows) {
            std::vector<int> slots{0, rows / 2, rows - 1};
            std::sort(slots.begin(), slots.end());
            slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
            return slots;
        };
        const auto run_select = [&](const Fixture& f) {
            const int max_rows = f.tokens / kRatio > kWideBlocks ? 16 : kMaxRows;
            for (int rows : {2, 3, 4, 5, 7, 8, 16, 64})
                if (rows <= max_rows)
                    for (int slot : slots_of(rows)) witness(f, rows, slot, launch_select, "fn_qsa_select", checks);
        };
        // fn_qsa_select_lanes: at most kLaneSlots rows, through the per-lane position table: first in the batch
        // the other kernels see (consecutive positions), then with each lane at an independent position.
        const auto run_lanes = [&](const Fixture& f) {
            for (int rows : {1, 2, 3, 4, 5, 8, 32}) {
                for (int slot : slots_of(rows))
                    witness(f, rows, slot, launch_select_lanes, "fn_qsa_select_lanes", checks, kPosPerRow);
                for (int slot : slots_of(rows))
                    witness(f, rows, slot, launch_select_lanes, "fn_qsa_select_lanes[spread]", checks, kPosPerRow, true);
            }
        };
        // fn_qsa_select_cl: a cluster of 8 CTAs a row, alone and over several rows at once.
        const auto run_cl = [&](const Fixture& f) {
            const auto cl8 = [](const Batch& b) { launch_select_cl(b, 8); };
            witness(f, 1, 0, cl8, "fn_qsa_select_cl[8]", checks);
            for (int rows : {3, 4, 5, 8}) {
                witness(f, rows, rows / 2, cl8, "fn_qsa_select_cl[8]", checks);
                witness(f, rows, rows - 1, cl8, "fn_qsa_select_cl[8]", checks);
            }
        };
        for (const Fixture& f : fixtures) run_select(f);
        const int n_select = checks;
        for (const Fixture& f : fixtures) run_lanes(f);
        const int n_lanes = checks - n_select;
        for (const Fixture& f : fixtures) run_cl(f);
        const int n_cl = checks - n_select - n_lanes;
        std::printf("fn_qsa_select: %d, fn_qsa_select_lanes: %d, fn_qsa_select_cl[8]: %d paired runs invariance verified\n",
                    n_select, n_lanes, n_cl);

        // Repeats: the same rows again through each kernel in a different batch shape and launch order, so a
        // result that depends on timing, on what was in the output buffers before, or on the launch order shows.
        for (int rep = 0; rep < 3; ++rep) {
            for (const Fixture& f : fixtures) {
                const int rows = 1 + rep * 3, slot = rep % rows;
                witness(f, rows, slot, launch_select, "fn_qsa_select", checks);
                witness(f, rows, slot, launch_select_lanes, "fn_qsa_select_lanes", checks, kPosPerRow);
                witness(f, rows, slot, launch_select_lanes, "fn_qsa_select_lanes[spread]", checks, kPosPerRow, true);
                witness(f, 1 + rep, rep, [](const Batch& b) { launch_select_cl(b, 8); }, "fn_qsa_select_cl[8]", checks);
            }
        }
    } catch (const Mismatch& m) {
        std::fprintf(stderr, "qsa_invariance: FAILED (%s) after %d checks\n", m.what.c_str(), checks);
        return 1;
    }
    check(cudaDeviceSynchronize(), "final synchronize");
    std::printf("PASS: %d paired runs; fn_qsa_select, fn_qsa_select_lanes and fn_qsa_select_cl[8] each equal the CPU oracle "
                "and are invariant to batch size and position\n", checks);
    return 0;
}
