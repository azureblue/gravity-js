// Barnes–Hut gravity on the CPU (2D, 32-bit Morton keys): freestanding C++
// compiled to wasm32 + SIMD128 (see Makefile). Each Web Worker runs one
// instance (src/cpu/bh_worker.js):
//
//   build()  : bounds -> Morton keys -> LSD radix sort -> quadtree over the
//              sorted bodies (top-down on key ranges, single-child chains
//              skipped), nodes in depth-first order with a skip pointer.
//              Every worker builds the whole tree (no shared memory); it is
//              O(n) next to the force work and runs in parallel.
//   forces() : for a range of sorted bodies, in groups of nearby bodies: one
//              stackless walk per group (opening test against the group's
//              bounding box, conservative for every body in it) collects an
//              interaction list (accepted nodes as single masses, bodies of
//              opened leaves), which is then evaluated with the SIMD kernel
//              of the all-pairs CPU page (simd.hpp). Returns accelerations
//              (without G); the main thread integrates.
//
// Same opening criterion as the GPU page: a node is one mass if
//   dist(com, group box) > size / theta + |com - box center|.
//
// Threads: the tree (built once by build() + prepare()) is shared; everything a
// force computation writes lives in a per-thread Ctx passed by pointer, so the
// same code runs with one memory per worker (bh.wasm, positions copied) or
// one shared memory for all workers (bh_shared.wasm, see bh_shared.js).

#include "simd.hpp"

struct Node {
    float cx, cy, cz, m;          // center of mass, mass
    float size, off;              // max extent of the bodies' box, |com - box center|
    float minx, miny, maxx, maxy; // bodies' bounding box (2D)
    uint first, count;            // range of sorted bodies
    uint next;                    // node after this subtree (skip pointer)
    uint leaf;                    // 1: no children, bodies are summed directly
    uint pad[2];
};

// Everything the walk touches for one node, in 32 bytes (half a cache line),
// refreshed at the start of forces() because `crit` depends on theta.
struct Hot {
    float cx, cy, cz, m;
    float crit;                   // size / theta + off: the node is one mass beyond this distance
    uint next;                    // skip pointer | LEAF
    uint first, count;
};
static const uint LEAF = 0x80000000u;

static const uint LIST_CAP = 4096;  // interaction list entries (64 KiB: stays in cache)
static const uint MAX_GROUP = 64;

// Per-thread state of a force computation.
struct Ctx {
    float lx[LIST_CAP], ly[LIST_CAP], lz[LIST_CAP], lm[LIST_CAP]; // interaction list
    float gacc[MAX_GROUP][3];                                    // the group's accelerations
    uint listLen;
    uint pad[3];
};

extern "C" uint ctx_bytes() { return (sizeof(Ctx) + 15u) & ~15u; }

// Tree, shared by all threads (set by build() and prepare(), carved from `work`).
static uint n_, padded_, nodeCount_, leafSize_;
static uint *keys_, *keys2_, *idx_, *idx2_;
static float *sx_, *sy_, *sz_, *sm_; // sorted bodies, x/y/z/m arrays
static Node* nodes_;
static Hot* hot_;

static inline uint align4(uint v) { return (v + 3u) & ~3u; }
static inline float fmin_(float a, float b) { return a < b ? a : b; }
static inline float fmax_(float a, float b) { return a > b ? a : b; }

static char* carve(char*& p, unsigned long bytes) {
    char* r = p;
    p += (bytes + 15u) & ~15ul;
    return r;
}

// Bytes of workspace build() needs for n bodies.
extern "C" uint workspace_bytes(uint n) {
    const unsigned long pad = align4(n);
    const unsigned long bytes = 4 * 4ul * n            // keys, keys2, idx, idx2
                              + 4 * 4ul * pad          // sx, sy, sz, sm
                              + (sizeof(Node) + sizeof(Hot)) * (2ul * n + 1) + 16 * 16;
    return (uint)bytes;
}

static inline uint spread16(uint x) {
    x &= 0xffffu;
    x = (x | (x << 8)) & 0x00ff00ffu;
    x = (x | (x << 4)) & 0x0f0f0f0fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}

static inline u32x4 spread16x4(u32x4 x) {
    x &= 0xffffu;
    x = (x | (x << 8)) & 0x00ff00ffu;
    x = (x | (x << 4)) & 0x0f0f0f0fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}

// LSD radix sort of (keys_, idx_) by key, 4 passes of 8 bits.
static void radixSort(uint n) {
    uint* k = keys_; uint* v = idx_; uint* k2 = keys2_; uint* v2 = idx2_;
    for (uint shift = 0; shift < 32; shift += 8) {
        uint count[256];
        for (uint d = 0; d < 256; d++) count[d] = 0;
        for (uint i = 0; i < n; i++) count[(k[i] >> shift) & 255u]++;
        uint sum = 0;
        for (uint d = 0; d < 256; d++) { const uint c = count[d]; count[d] = sum; sum += c; }
        for (uint i = 0; i < n; i++) {
            const uint dst = count[(k[i] >> shift) & 255u]++;
            k2[dst] = k[i];
            v2[dst] = v[i];
        }
        uint* t = k; k = k2; k2 = t;
        t = v; v = v2; v2 = t;
    }
    // 4 passes: the result is back in keys_/idx_.
}

static void finishLeaf(Node& nd) {
    float m = 0, cx = 0, cy = 0, cz = 0;
    float minx = sx_[nd.first], maxx = minx, miny = sy_[nd.first], maxy = miny;
    for (uint i = nd.first; i < nd.first + nd.count; i++) {
        const float mi = sm_[i];
        m += mi; cx += mi * sx_[i]; cy += mi * sy_[i]; cz += mi * sz_[i];
        minx = fmin_(minx, sx_[i]); maxx = fmax_(maxx, sx_[i]);
        miny = fmin_(miny, sy_[i]); maxy = fmax_(maxy, sy_[i]);
    }
    if (m > 0) { cx /= m; cy /= m; cz /= m; }
    else { cx = (minx + maxx) * 0.5f; cy = (miny + maxy) * 0.5f; cz = sz_[nd.first]; }
    // m x / m may round one ulp outside the box: a one-body leaf (size 0, crit 0)
    // would then be a far mass to its own body, which attracts itself (in float,
    // at 20 AU an ulp is 2e-6: with softening 1e-5, an enormous force). Clamped,
    // its center of mass is exactly the body's position: distance 0, never far.
    cx = fmin_(fmax_(cx, minx), maxx); cy = fmin_(fmax_(cy, miny), maxy);
    nd.m = m; nd.cx = cx; nd.cy = cy; nd.cz = cz;
    nd.minx = minx; nd.maxx = maxx; nd.miny = miny; nd.maxy = maxy;
}

// Builds the subtree over sorted bodies [first, first + count) whose keys agree
// above bit `level + 2`; returns its node index.
static uint buildNode(uint first, uint count, int level) {
    // Skip levels where all bodies share the same 2-bit digit (sorted: compare ends).
    const uint lastKey = keys_[first + count - 1];
    while (level >= 0 && ((keys_[first] >> level) & 3u) == ((lastKey >> level) & 3u)) level -= 2;

    const uint id = nodeCount_++;
    Node& nd = nodes_[id];
    nd.first = first;
    nd.count = count;
    if (count <= leafSize_ || level < 0) { // small, or identical keys
        nd.leaf = 1;
        finishLeaf(nd);
        nd.next = nodeCount_;
    } else {
        nd.leaf = 0;
        // Children: sorted, so each 2-bit digit is a contiguous range.
        uint start = first;
        const uint end = first + count;
        for (uint digit = 0; digit < 4 && start < end; digit++) {
            uint lo = start, hi = end; // first index whose digit > `digit`
            while (lo < hi) {
                const uint mid = (lo + hi) >> 1;
                if (((keys_[mid] >> level) & 3u) <= digit) lo = mid + 1; else hi = mid;
            }
            if (lo > start) buildNode(start, lo - start, level - 2);
            start = lo;
        }
        // Aggregate the children (they follow this node in depth-first order).
        float m = 0, cx = 0, cy = 0, cz = 0;
        float minx = 3.4e38f, miny = 3.4e38f, maxx = -3.4e38f, maxy = -3.4e38f;
        for (uint c = id + 1; c < nodeCount_; c = nodes_[c].next) {
            const Node& ch = nodes_[c];
            m += ch.m; cx += ch.m * ch.cx; cy += ch.m * ch.cy; cz += ch.m * ch.cz;
            minx = fmin_(minx, ch.minx); maxx = fmax_(maxx, ch.maxx);
            miny = fmin_(miny, ch.miny); maxy = fmax_(maxy, ch.maxy);
        }
        Node& self = nodes_[id]; // re-fetch: children were written after `nd`
        if (m > 0) { cx /= m; cy /= m; cz /= m; }
        else { cx = (minx + maxx) * 0.5f; cy = (miny + maxy) * 0.5f; cz = 0; }
        cx = fmin_(fmax_(cx, minx), maxx); cy = fmin_(fmax_(cy, miny), maxy); // see finishLeaf
        self.m = m; self.cx = cx; self.cy = cy; self.cz = cz;
        self.minx = minx; self.maxx = maxx; self.miny = miny; self.maxy = maxy;
        self.next = nodeCount_;
    }
    Node& done = nodes_[id];
    const float ex = done.maxx - done.minx, ey = done.maxy - done.miny;
    done.size = fmax_(ex, ey);
    const float ox = done.cx - (done.minx + done.maxx) * 0.5f, oy = done.cy - (done.miny + done.maxy) * 0.5f;
    done.off = __builtin_sqrtf(ox * ox + oy * oy);
    return id;
}

// pos: n bodies as (x, y, z, m). Returns the number of tree nodes.
extern "C" uint build(const float* pos, uint n, char* work, uint leafSize) {
    char* p = work;
    n_ = n;
    padded_ = align4(n);
    leafSize_ = leafSize < 1 ? 1 : leafSize;
    keys_ = (uint*)carve(p, 4ul * n);
    keys2_ = (uint*)carve(p, 4ul * n);
    idx_ = (uint*)carve(p, 4ul * n);
    idx2_ = (uint*)carve(p, 4ul * n);
    sx_ = (float*)carve(p, 4ul * padded_);
    sy_ = (float*)carve(p, 4ul * padded_);
    sz_ = (float*)carve(p, 4ul * padded_);
    sm_ = (float*)carve(p, 4ul * padded_);
    nodes_ = (Node*)carve(p, sizeof(Node) * (2ul * n + 1));
    hot_ = (Hot*)carve(p, sizeof(Hot) * (2ul * n + 1));

    // Bounds (square domain): a body (x, y, z, m) is one vector, so min/max of
    // all components at once. pos is 16-byte aligned.
    f32x4 lo = load(pos), hi = lo;
    for (uint i = 1; i < n; i++) {
        const f32x4 v = load(pos + 4 * i);
        lo = __builtin_wasm_pmin_f32x4(lo, v);
        hi = __builtin_wasm_pmax_f32x4(hi, v);
    }
    const float minx = lo[0], miny = lo[1];
    const float size = fmax_(fmax_(hi[0] - minx, hi[1] - miny), 1e-20f) * 1.0001f;
    const float scale = 65536.0f / size;

    // Morton keys, 4 bodies at a time: transpose 4 bodies to x/y vectors,
    // quantize, interleave the bits with vector shifts and masks.
    const f32x4 vmin = {minx, minx, minx, minx}, vminy = {miny, miny, miny, miny};
    const f32x4 vscale = splat(scale), zero = splat(0.0f), top = splat(65535.0f);
    uint i = 0;
    for (; i + 4 <= n; i += 4) {
        const f32x4 b0 = load(pos + 4 * i), b1 = load(pos + 4 * i + 4), b2 = load(pos + 4 * i + 8), b3 = load(pos + 4 * i + 12);
        const f32x4 xy01 = __builtin_shufflevector(b0, b1, 0, 4, 1, 5); // x0 x1 y0 y1
        const f32x4 xy23 = __builtin_shufflevector(b2, b3, 0, 4, 1, 5); // x2 x3 y2 y3
        const f32x4 xs = __builtin_shufflevector(xy01, xy23, 0, 1, 4, 5);
        const f32x4 ys = __builtin_shufflevector(xy01, xy23, 2, 3, 6, 7);
        const f32x4 qx = __builtin_wasm_pmin_f32x4(__builtin_wasm_pmax_f32x4((xs - vmin) * vscale, zero), top);
        const f32x4 qy = __builtin_wasm_pmin_f32x4(__builtin_wasm_pmax_f32x4((ys - vminy) * vscale, zero), top);
        const u32x4 key = spread16x4(__builtin_convertvector(qx, u32x4)) | (spread16x4(__builtin_convertvector(qy, u32x4)) << 1);
        *(u32x4*)(keys_ + i) = key; // keys_ is 16-byte aligned, i % 4 == 0
        *(u32x4*)(idx_ + i) = (u32x4){i, i + 1, i + 2, i + 3};
    }
    for (; i < n; i++) {
        const float qx = fmin_(fmax_((pos[4 * i] - minx) * scale, 0.0f), 65535.0f);
        const float qy = fmin_(fmax_((pos[4 * i + 1] - miny) * scale, 0.0f), 65535.0f);
        keys_[i] = spread16((uint)qx) | (spread16((uint)qy) << 1);
        idx_[i] = i;
    }
    radixSort(n);

    // Sorted bodies as x/y/z/m arrays (4x4 transposes); padding has m = 0 (adds nothing).
    uint k = 0;
    for (; k + 4 <= n; k += 4) {
        const f32x4 b0 = load(pos + 4 * idx_[k]), b1 = load(pos + 4 * idx_[k + 1]);
        const f32x4 b2 = load(pos + 4 * idx_[k + 2]), b3 = load(pos + 4 * idx_[k + 3]);
        const f32x4 xy01 = __builtin_shufflevector(b0, b1, 0, 4, 1, 5), xy23 = __builtin_shufflevector(b2, b3, 0, 4, 1, 5);
        const f32x4 zm01 = __builtin_shufflevector(b0, b1, 2, 6, 3, 7), zm23 = __builtin_shufflevector(b2, b3, 2, 6, 3, 7);
        *(f32x4*)(sx_ + k) = __builtin_shufflevector(xy01, xy23, 0, 1, 4, 5);
        *(f32x4*)(sy_ + k) = __builtin_shufflevector(xy01, xy23, 2, 3, 6, 7);
        *(f32x4*)(sz_ + k) = __builtin_shufflevector(zm01, zm23, 0, 1, 4, 5);
        *(f32x4*)(sm_ + k) = __builtin_shufflevector(zm01, zm23, 2, 3, 6, 7);
    }
    for (; k < padded_; k++) {
        const bool real = k < n;
        const uint j = real ? idx_[k] : 0;
        sx_[k] = real ? pos[4 * j] : 0.0f;
        sy_[k] = real ? pos[4 * j + 1] : 0.0f;
        sz_[k] = real ? pos[4 * j + 2] : 0.0f;
        sm_[k] = real ? pos[4 * j + 3] : 0.0f;
    }

    nodeCount_ = 0;
    buildNode(0, n, 30);
    return nodeCount_;
}

// Compact walk records for this theta (once per step, after build()).
extern "C" void prepare(float theta) {
    const float invTheta = 1.0f / fmax_(theta, 0.05f);
    for (uint i = 0; i < nodeCount_; i++) {
        const Node& nd = nodes_[i];
        hot_[i] = {nd.cx, nd.cy, nd.cz, nd.m, nd.size * invTheta + nd.off, nd.next | (nd.leaf ? LEAF : 0u), nd.first, nd.count};
    }
}

// Evaluates the list for the group's bodies [gfirst, gfirst + gcount) and empties it.
static void flush(Ctx* c, uint gfirst, uint gcount, float eps2) {
    const uint padded = align4(c->listLen);
    for (uint j = c->listLen; j < padded; j++) { c->lx[j] = 0; c->ly[j] = 0; c->lz[j] = 0; c->lm[j] = 0; }
    for (uint k = 0; k < gcount; k += 2) {
        const uint i0 = gfirst + k, i1 = (k + 1 < gcount) ? i0 + 1 : i0;
        const float p0[3] = {sx_[i0], sy_[i0], sz_[i0]}, p1[3] = {sx_[i1], sy_[i1], sz_[i1]};
        float a1[3] = {0, 0, 0};
        float* a1dst = (k + 1 < gcount) ? c->gacc[k + 1] : a1; // odd tail: second target is a dummy
        pull2(c->lx, c->ly, c->lz, c->lm, padded, p0, p1, eps2, c->gacc[k], a1dst);
    }
    c->listLen = 0;
}

static inline void push(Ctx* c, float x, float y, float z, float m, uint gfirst, uint gcount, float eps2) {
    if (c->listLen == LIST_CAP) flush(c, gfirst, gcount, eps2);
    const uint l = c->listLen++;
    c->lx[l] = x; c->ly[l] = y; c->lz[l] = z; c->lm[l] = m;
}

// Appends sorted bodies [first, first + count) to the list, 4 at a time.
static void pushRange(Ctx* c, uint first, uint count, uint gfirst, uint gcount, float eps2) {
    while (count > 0) {
        if (c->listLen == LIST_CAP) flush(c, gfirst, gcount, eps2);
        const uint l = c->listLen;
        const uint take = (count < LIST_CAP - l) ? count : LIST_CAP - l;
        uint j = 0;
        for (; j + 4 <= take; j += 4) {
            storeu(c->lx + l + j, loadu(sx_ + first + j));
            storeu(c->ly + l + j, loadu(sy_ + first + j));
            storeu(c->lz + l + j, loadu(sz_ + first + j));
            storeu(c->lm + l + j, loadu(sm_ + first + j));
        }
        for (; j < take; j++) {
            c->lx[l + j] = sx_[first + j]; c->ly[l + j] = sy_[first + j];
            c->lz[l + j] = sz_[first + j]; c->lm[l + j] = sm_[first + j];
        }
        c->listLen += take;
        first += take;
        count -= take;
    }
}

// Accelerations (without G) of sorted bodies [first, first + count), in groups
// of groupSize, using the tree from build() + prepare(). Writes outIdx[k]
// (original index) and outAcc[4k..4k+2]. Returns the number of interactions.
extern "C" double forces(Ctx* c, uint first, uint count, float eps2, uint groupSize,
                         uint* outIdx, float* outAcc) {
    if (groupSize > MAX_GROUP) groupSize = MAX_GROUP;
    if (groupSize < 1) groupSize = 1;
    double interactions = 0;

    for (uint g = first; g < first + count; g += groupSize) {
        const uint gcount = (g + groupSize <= first + count) ? groupSize : first + count - g;
        float bminx = sx_[g], bmaxx = bminx, bminy = sy_[g], bmaxy = bminy;
        for (uint i = g; i < g + gcount; i++) {
            bminx = fmin_(bminx, sx_[i]); bmaxx = fmax_(bmaxx, sx_[i]);
            bminy = fmin_(bminy, sy_[i]); bmaxy = fmax_(bmaxy, sy_[i]);
            c->gacc[i - g][0] = c->gacc[i - g][1] = c->gacc[i - g][2] = 0;
        }
        c->listLen = 0;
        uint listed = 0;

        // Stackless walk: descend into node + 1, or skip to node.next.
        for (uint node = 0; node < nodeCount_;) {
            const Hot& h = hot_[node];
            const float dx = fmax_(fmax_(bminx - h.cx, h.cx - bmaxx), 0.0f);
            const float dy = fmax_(fmax_(bminy - h.cy, h.cy - bmaxy), 0.0f);
            if (dx * dx + dy * dy > h.crit * h.crit) {
                push(c, h.cx, h.cy, h.cz, h.m, g, gcount, eps2); // far from the whole group
                listed++;
                node = h.next & ~LEAF;
            } else if (h.next & LEAF) {
                pushRange(c, h.first, h.count, g, gcount, eps2); // opened leaf: its bodies
                listed += h.count;
                node = h.next & ~LEAF;
            } else {
                node++;
            }
        }
        flush(c, g, gcount, eps2);
        interactions += (double)listed * gcount;

        for (uint i = g; i < g + gcount; i++) {
            const uint k = i - first;
            outIdx[k] = idx_[i];
            outAcc[4 * k] = c->gacc[i - g][0];
            outAcc[4 * k + 1] = c->gacc[i - g][1];
            outAcc[4 * k + 2] = c->gacc[i - g][2];
            outAcc[4 * k + 3] = 0;
        }
    }
    return interactions;
}

// Kick + drift for the bodies forces() just computed (shared-memory mode: each
// worker integrates its own bodies in place; forces() only reads sorted copies).
extern "C" void kick_drift(float* pos, float* vel, const uint* idx, const float* acc, uint count, float kick, float dt) {
    for (uint k = 0; k < count; k++) {
        float* p = pos + 4 * idx[k];
        float* v = vel + 4 * idx[k];
        for (uint c = 0; c < 3; c++) {
            v[c] += acc[4 * k + c] * kick;
            p[c] += v[c] * dt;
        }
    }
}
