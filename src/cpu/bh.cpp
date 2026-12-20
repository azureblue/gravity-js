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

static const uint LIST_CAP = 4096;  // interaction list entries (64 KiB: stays in cache)
static const uint MAX_GROUP = 64;

// Workspace (set by build(), carved from `work`).
static uint n_, padded_, nodeCount_, leafSize_;
static uint *keys_, *keys2_, *idx_, *idx2_;
static float *sx_, *sy_, *sz_, *sm_; // sorted bodies, x/y/z/m arrays
static Node* nodes_;
static float *lx_, *ly_, *lz_, *lm_; // interaction list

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
                              + sizeof(Node) * (2ul * n + 1)
                              + 4 * 4ul * LIST_CAP + 16 * 16;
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
    lx_ = (float*)carve(p, 4ul * LIST_CAP);
    ly_ = (float*)carve(p, 4ul * LIST_CAP);
    lz_ = (float*)carve(p, 4ul * LIST_CAP);
    lm_ = (float*)carve(p, 4ul * LIST_CAP);

    // Bounds (square domain) and Morton keys.
    float minx = pos[0], maxx = minx, miny = pos[1], maxy = miny;
    for (uint i = 1; i < n; i++) {
        minx = fmin_(minx, pos[4 * i]); maxx = fmax_(maxx, pos[4 * i]);
        miny = fmin_(miny, pos[4 * i + 1]); maxy = fmax_(maxy, pos[4 * i + 1]);
    }
    const float size = fmax_(fmax_(maxx - minx, maxy - miny), 1e-20f) * 1.0001f;
    const float scale = 65536.0f / size;
    for (uint i = 0; i < n; i++) {
        const float qx = fmin_(fmax_((pos[4 * i] - minx) * scale, 0.0f), 65535.0f);
        const float qy = fmin_(fmax_((pos[4 * i + 1] - miny) * scale, 0.0f), 65535.0f);
        keys_[i] = spread16((uint)qx) | (spread16((uint)qy) << 1);
        idx_[i] = i;
    }
    radixSort(n);

    // Sorted bodies as x/y/z/m arrays; padding has m = 0 (adds nothing).
    for (uint i = 0; i < padded_; i++) {
        const bool real = i < n;
        const uint j = real ? idx_[i] : 0;
        sx_[i] = real ? pos[4 * j] : 0.0f;
        sy_[i] = real ? pos[4 * j + 1] : 0.0f;
        sz_[i] = real ? pos[4 * j + 2] : 0.0f;
        sm_[i] = real ? pos[4 * j + 3] : 0.0f;
    }

    nodeCount_ = 0;
    buildNode(0, n, 30);
    return nodeCount_;
}

// Group state while walking/evaluating.
static float gacc_[MAX_GROUP][3];
static uint listLen_;

// Evaluates the list for the group's bodies [gfirst, gfirst + gcount) and empties it.
static void flush(uint gfirst, uint gcount, float eps2) {
    const uint padded = align4(listLen_);
    for (uint j = listLen_; j < padded; j++) { lx_[j] = 0; ly_[j] = 0; lz_[j] = 0; lm_[j] = 0; }
    for (uint k = 0; k < gcount; k += 2) {
        const uint i0 = gfirst + k, i1 = (k + 1 < gcount) ? i0 + 1 : i0;
        const float p0[3] = {sx_[i0], sy_[i0], sz_[i0]}, p1[3] = {sx_[i1], sy_[i1], sz_[i1]};
        float a1[3] = {0, 0, 0};
        float* a1dst = (k + 1 < gcount) ? gacc_[k + 1] : a1; // odd tail: second target is a dummy
        pull2(lx_, ly_, lz_, lm_, padded, p0, p1, eps2, gacc_[k], a1dst);
    }
    listLen_ = 0;
}

static inline void push(float x, float y, float z, float m, uint gfirst, uint gcount, float eps2) {
    if (listLen_ == LIST_CAP) flush(gfirst, gcount, eps2);
    lx_[listLen_] = x; ly_[listLen_] = y; lz_[listLen_] = z; lm_[listLen_] = m;
    listLen_++;
}

// Accelerations (without G) of sorted bodies [first, first + count), in groups
// of groupSize. Writes outIdx[k] (original index) and outAcc[4k..4k+2].
// Returns the number of interactions.
extern "C" double forces(uint first, uint count, float theta, float eps2, uint groupSize,
                         uint* outIdx, float* outAcc) {
    if (groupSize > MAX_GROUP) groupSize = MAX_GROUP;
    if (groupSize < 1) groupSize = 1;
    const float invTheta = 1.0f / fmax_(theta, 0.05f);
    double interactions = 0;

    for (uint g = first; g < first + count; g += groupSize) {
        const uint gcount = (g + groupSize <= first + count) ? groupSize : first + count - g;
        float bminx = sx_[g], bmaxx = bminx, bminy = sy_[g], bmaxy = bminy;
        for (uint i = g; i < g + gcount; i++) {
            bminx = fmin_(bminx, sx_[i]); bmaxx = fmax_(bmaxx, sx_[i]);
            bminy = fmin_(bminy, sy_[i]); bmaxy = fmax_(bmaxy, sy_[i]);
            gacc_[i - g][0] = gacc_[i - g][1] = gacc_[i - g][2] = 0;
        }
        listLen_ = 0;
        uint listed = 0;

        // Stackless walk: descend into node + 1, or skip to node.next.
        for (uint node = 0; node < nodeCount_;) {
            const Node& nd = nodes_[node];
            const float dx = fmax_(fmax_(bminx - nd.cx, nd.cx - bmaxx), 0.0f);
            const float dy = fmax_(fmax_(bminy - nd.cy, nd.cy - bmaxy), 0.0f);
            const float crit = nd.size * invTheta + nd.off;
            if (dx * dx + dy * dy > crit * crit) {
                push(nd.cx, nd.cy, nd.cz, nd.m, g, gcount, eps2); // far from the whole group
                listed++;
                node = nd.next;
            } else if (nd.leaf) {
                for (uint i = nd.first; i < nd.first + nd.count; i++) push(sx_[i], sy_[i], sz_[i], sm_[i], g, gcount, eps2);
                listed += nd.count;
                node = nd.next;
            } else {
                node++;
            }
        }
        flush(g, gcount, eps2);
        interactions += (double)listed * gcount;

        for (uint i = g; i < g + gcount; i++) {
            const uint k = i - first;
            outIdx[k] = idx_[i];
            outAcc[4 * k] = gacc_[i - g][0];
            outAcc[4 * k + 1] = gacc_[i - g][1];
            outAcc[4 * k + 2] = gacc_[i - g][2];
            outAcc[4 * k + 3] = 0;
        }
    }
    return interactions;
}
