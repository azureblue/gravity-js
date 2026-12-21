// Barnes–Hut tree over an arbitrary subset of bodies, for the hierarchical
// integrator: accelerations of every member from all other members, plus each
// member's shortest pair time step (direct pairs exactly; distant nodes through
// a conservative free-fall estimate).
//
// 2D (quadtree on x/y over 32-bit Morton keys, z carried along); freestanding
// C++ (memory from a caller-provided Arena), templated on the float type.
#pragma once
#include "hhs_core.hpp"

namespace hhs {

// Bump allocator over caller-provided memory, with stack-like release.
struct Arena {
    char* base;
    unsigned long size, used = 0;
    template <typename T>
    T* alloc(unsigned long count) {
        const unsigned long bytes = (count * sizeof(T) + 15ul) & ~15ul;
        if (used + bytes > size) __builtin_trap(); // caller provided too little memory
        T* p = (T*)(base + used);
        used += bytes;
        return p;
    }
    unsigned long mark() const { return used; }
    void release(unsigned long m) { used = m; }
};

template <typename Real>
struct TreeNode {
    Real cx, cy, cz, m;            // center of mass, mass
    Real minx, miny, maxx, maxy;   // bounding box of the bodies
    Real reach;                    // every body is within `reach` of the center of mass
    Real crit;                     // accepted as one mass beyond this distance (size/theta + offset)
    uint first, count;             // range of sorted bodies
    uint next;                     // node after this subtree (skip pointer)
    uint leaf;
};

template <typename Real>
class Tree {
public:
    // Memory for a tree over n bodies (upper bound).
    static unsigned long bytes(uint n) {
        return (unsigned long)n * (4 * 4 + 8 * sizeof(Real)) + (2ul * n + 2) * sizeof(TreeNode<Real>) + 64 * 16;
    }

    // Accelerations within `set` and per-body shortest pair steps, written in set
    // order (ax[k] for body set[k]). Returns interactions computed.
    // groupSize > 1: one walk per group of consecutive (nearby) bodies, collecting
    // interaction lists evaluated in tight loops; 1: the per-body reference walk.
    static double compute(const Bodies<Real>& b, const Params<Real>& p, const uint* set, uint n, Real theta,
                          uint leafSize, Arena& arena, Real* ax, Real* ay, Real* az, Real* tau, uint groupSize = 16) {
        const unsigned long mark = arena.mark();
        Tree t;
        t.build(b, set, n, leafSize, theta, arena);
        const double inter = groupSize > 1 ? t.walkGroups(p, groupSize, arena, ax, ay, az, tau)
                                           : t.walk(b, p, set, ax, ay, az, tau);
        arena.release(mark);
        return inter;
    }

private:
    uint n = 0, nodeCount = 0, leafSize = 8;
    uint *keys, *order;                 // Morton keys and set positions, sorted
    Real *x, *y, *z, *m, *vx, *vy, *vz; // sorted copies
    TreeNode<Real>* nodes;

    static uint spread16(uint v) {
        v &= 0xffffu;
        v = (v | (v << 8)) & 0x00ff00ffu;
        v = (v | (v << 4)) & 0x0f0f0f0fu;
        v = (v | (v << 2)) & 0x33333333u;
        v = (v | (v << 1)) & 0x55555555u;
        return v;
    }

    void build(const Bodies<Real>& b, const uint* set, uint count, uint leaf, Real theta, Arena& a) {
        n = count;
        leafSize = leaf < 1 ? 1 : leaf;
        keys = a.alloc<uint>(n);
        order = a.alloc<uint>(n);
        uint* keys2 = a.alloc<uint>(n);
        uint* order2 = a.alloc<uint>(n);
        x = a.alloc<Real>(n); y = a.alloc<Real>(n); z = a.alloc<Real>(n); m = a.alloc<Real>(n);
        vx = a.alloc<Real>(n); vy = a.alloc<Real>(n); vz = a.alloc<Real>(n);
        nodes = a.alloc<TreeNode<Real>>(2ul * n + 2);

        Real minx = b.x[set[0]], maxx = minx, miny = b.y[set[0]], maxy = miny;
        for (uint k = 1; k < n; k++) {
            const uint i = set[k];
            if (b.x[i] < minx) minx = b.x[i];
            if (b.x[i] > maxx) maxx = b.x[i];
            if (b.y[i] < miny) miny = b.y[i];
            if (b.y[i] > maxy) maxy = b.y[i];
        }
        Real size = maxx - minx > maxy - miny ? maxx - minx : maxy - miny;
        if (size <= 0) size = 1;
        const Real scale = Real(65535.999) / (size * Real(1.0001));
        for (uint k = 0; k < n; k++) {
            const uint i = set[k];
            const uint qx = (uint)((b.x[i] - minx) * scale), qy = (uint)((b.y[i] - miny) * scale);
            keys[k] = spread16(qx) | (spread16(qy) << 1);
            order[k] = k;
        }
        // LSD radix sort, 4 x 8 bits (stable).
        uint *k1 = keys, *o1 = order, *k2 = keys2, *o2 = order2;
        for (uint shift = 0; shift < 32; shift += 8) {
            uint cnt[257];
            for (uint d = 0; d < 257; d++) cnt[d] = 0;
            for (uint k = 0; k < n; k++) cnt[((k1[k] >> shift) & 255u) + 1]++;
            for (uint d = 0; d < 256; d++) cnt[d + 1] += cnt[d];
            for (uint k = 0; k < n; k++) {
                const uint dst = cnt[(k1[k] >> shift) & 255u]++;
                k2[dst] = k1[k];
                o2[dst] = o1[k];
            }
            uint* t = k1; k1 = k2; k2 = t;
            t = o1; o1 = o2; o2 = t;
        }
        keys = k1; order = o1; // after 4 passes: the original arrays
        for (uint k = 0; k < n; k++) {
            const uint i = set[order[k]];
            x[k] = b.x[i]; y[k] = b.y[i]; z[k] = b.z[i]; m[k] = b.m[i];
            vx[k] = b.vx[i]; vy[k] = b.vy[i]; vz[k] = b.vz[i];
        }
        nodeCount = 0;
        buildNode(0, n, 30, theta);
    }

    uint buildNode(uint first, uint count, int level, Real theta) {
        const uint lastKey = keys[first + count - 1];
        while (level >= 0 && ((keys[first] >> level) & 3u) == ((lastKey >> level) & 3u)) level -= 2;
        const uint id = nodeCount++;
        nodes[id].first = first;
        nodes[id].count = count;
        Real mt = 0, cx = 0, cy = 0, cz = 0, minx = x[first], maxx = minx, miny = y[first], maxy = miny;
        if (count <= leafSize || level < 0) {
            nodes[id].leaf = 1;
            for (uint k = first; k < first + count; k++) {
                mt += m[k]; cx += m[k] * x[k]; cy += m[k] * y[k]; cz += m[k] * z[k];
                if (x[k] < minx) minx = x[k];
                if (x[k] > maxx) maxx = x[k];
                if (y[k] < miny) miny = y[k];
                if (y[k] > maxy) maxy = y[k];
            }
        } else {
            nodes[id].leaf = 0;
            uint start = first;
            const uint end = first + count;
            for (uint digit = 0; digit < 4 && start < end; digit++) {
                uint lo = start, hi = end;
                while (lo < hi) {
                    const uint mid = (lo + hi) >> 1;
                    if (((keys[mid] >> level) & 3u) <= digit) lo = mid + 1; else hi = mid;
                }
                if (lo > start) buildNode(start, lo - start, level - 2, theta);
                start = lo;
            }
            minx = maxx = miny = maxy = 0;
            bool firstChild = true;
            for (uint c = id + 1; c < nodeCount; c = nodes[c].next) {
                const TreeNode<Real>& ch = nodes[c];
                mt += ch.m; cx += ch.m * ch.cx; cy += ch.m * ch.cy; cz += ch.m * ch.cz;
                if (firstChild || ch.minx < minx) minx = ch.minx;
                if (firstChild || ch.maxx > maxx) maxx = ch.maxx;
                if (firstChild || ch.miny < miny) miny = ch.miny;
                if (firstChild || ch.maxy > maxy) maxy = ch.maxy;
                firstChild = false;
            }
        }
        TreeNode<Real>& nd = nodes[id];
        if (mt > 0) { cx /= mt; cy /= mt; cz /= mt; }
        else { cx = (minx + maxx) / 2; cy = (miny + maxy) / 2; cz = 0; }
        nd.cx = cx; nd.cy = cy; nd.cz = cz; nd.m = mt;
        nd.minx = minx; nd.maxx = maxx; nd.miny = miny; nd.maxy = maxy;
        const Real ex = maxx - minx, ey = maxy - miny, size = ex > ey ? ex : ey;
        const Real ox = cx - (minx + maxx) / 2, oy = cy - (miny + maxy) / 2;
        const Real off = sqrt_(ox * ox + oy * oy);
        nd.reach = off + sqrt_(ex * ex + ey * ey) / 2;
        nd.crit = size / theta + off;
        nd.next = nodeCount;
        return id;
    }

    // Grouped walk: for each group of up to g consecutive sorted bodies, one walk
    // tested against the group's bounding box (conservative for every body in it)
    // collects accepted nodes and the bodies of opened leaves; both lists are then
    // evaluated for every body of the group in tight loops over contiguous arrays.
    double walkGroups(const Params<Real>& p, uint g, Arena& a, Real* ax, Real* ay, Real* az, Real* tau) {
        // Lists: at most every node / every body once per group.
        Real *nx = a.alloc<Real>(nodeCount), *ny = a.alloc<Real>(nodeCount), *nz = a.alloc<Real>(nodeCount);
        Real *nm = a.alloc<Real>(nodeCount), *nr = a.alloc<Real>(nodeCount);
        uint* lb = a.alloc<uint>(n);
        Real *bx = a.alloc<Real>(n), *by = a.alloc<Real>(n), *bz = a.alloc<Real>(n), *bm = a.alloc<Real>(n);
        Real *bvx = a.alloc<Real>(n), *bvy = a.alloc<Real>(n), *bvz = a.alloc<Real>(n);
        const Real rt2 = sqrt_(Real(2));
        double inter = 0;
        for (uint g0 = 0; g0 < n; g0 += g) {
            const uint g1 = g0 + g < n ? g0 + g : n;
            Real minx = x[g0], maxx = minx, miny = y[g0], maxy = miny;
            for (uint k = g0 + 1; k < g1; k++) {
                if (x[k] < minx) minx = x[k];
                if (x[k] > maxx) maxx = x[k];
                if (y[k] < miny) miny = y[k];
                if (y[k] > maxy) maxy = y[k];
            }
            uint nn = 0, nb = 0;
            for (uint node = 0; node < nodeCount;) {
                const TreeNode<Real>& nd = nodes[node];
                Real dx = minx - nd.cx > nd.cx - maxx ? minx - nd.cx : nd.cx - maxx;
                Real dy = miny - nd.cy > nd.cy - maxy ? miny - nd.cy : nd.cy - maxy;
                if (dx < 0) dx = 0;
                if (dy < 0) dy = 0;
                if (dx * dx + dy * dy > nd.crit * nd.crit) {
                    nx[nn] = nd.cx; ny[nn] = nd.cy; nz[nn] = nd.cz; nm[nn] = nd.m; nr[nn] = nd.reach; nn++;
                    node = nd.next;
                } else if (nd.leaf) {
                    for (uint j = nd.first; j < nd.first + nd.count; j++) lb[nb++] = j;
                    node = nd.next;
                } else {
                    node++;
                }
            }
            for (uint l = 0; l < nb; l++) {
                const uint j = lb[l];
                bx[l] = x[j]; by[l] = y[j]; bz[l] = z[j]; bm[l] = m[j]; bvx[l] = vx[j]; bvy[l] = vy[j]; bvz[l] = vz[j];
            }
            for (uint k = g0; k < g1; k++) {
                const Real px = x[k], py = y[k], pz = z[k], pm = m[k];
                // Forces: pure arithmetic over contiguous arrays (vectorizable).
                // The body itself is in the body list and adds nothing (d = 0).
                Real a0 = 0, a1 = 0, a2 = 0;
                for (uint l = 0; l < nn; l++) {
                    const Real dx = nx[l] - px, dy = ny[l] - py, dz = nz[l] - pz;
                    const Real r2 = dx * dx + dy * dy + dz * dz + p.eps2, inv = 1 / sqrt_(r2), s = p.G * nm[l] * inv * inv * inv;
                    a0 += dx * s; a1 += dy * s; a2 += dz * s;
                }
                for (uint l = 0; l < nb; l++) {
                    const Real dx = bx[l] - px, dy = by[l] - py, dz = bz[l] - pz;
                    const Real r2 = dx * dx + dy * dy + dz * dz + p.eps2, inv = 1 / sqrt_(r2), s = p.G * bm[l] * inv * inv * inv;
                    a0 += dx * s; a1 += dy * s; a2 += dz * s;
                }
                // Steps: nodes by a conservative free-fall estimate (their mass at the
                // nearest point any of their bodies can be), listed bodies exactly.
                Real t = Real(1e300);
                for (uint l = 0; l < nn; l++) {
                    const Real dx = nx[l] - px, dy = ny[l] - py, dz = nz[l] - pz;
                    Real dmin = sqrt_(dx * dx + dy * dy + dz * dz) - nr[l];
                    if (dmin < 0) dmin = 0;
                    const Real r2 = dmin * dmin + p.eps2, r = sqrt_(r2);
                    const Real tn = p.eta * sqrt_(r2 * r / (p.G * (pm + nm[l]))) / rt2;
                    t = tn < t ? tn : t;
                }
                for (uint l = 0; l < nb; l++) {
                    if (lb[l] == k) continue;
                    const Real tp = pairStepRaw(p, bx[l] - px, by[l] - py, bz[l] - pz, bvx[l] - vx[k], bvy[l] - vy[k], bvz[l] - vz[k], pm + bm[l]);
                    t = tp < t ? tp : t;
                }
                const uint i = order[k];
                ax[i] = a0; ay[i] = a1; az[i] = a2; tau[i] = t;
            }
            inter += double(g1 - g0) * (nn + nb - 1);
        }
        return inter;
    }

    // Per-body stackless walk (reference: scalar, one walk per body).
    double walk(const Bodies<Real>&, const Params<Real>& p, const uint*,
                Real* ax, Real* ay, Real* az, Real* tau) {
        double inter = 0;
        for (uint k = 0; k < n; k++) {
            Real a0 = 0, a1 = 0, a2 = 0, t = Real(1e300);
            const Real px = x[k], py = y[k], pz = z[k];
            for (uint node = 0; node < nodeCount;) {
                const TreeNode<Real>& nd = nodes[node];
                const Real dx = nd.cx - px, dy = nd.cy - py, dz = nd.cz - pz;
                const Real d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > nd.crit * nd.crit) {
                    const Real r2 = d2 + p.eps2, inv = 1 / sqrt_(r2), s = p.G * nd.m * inv * inv * inv;
                    a0 += dx * s; a1 += dy * s; a2 += dz * s;
                    // Free-fall step against the node's mass at its nearest possible body.
                    const Real dmin = sqrt_(d2) - nd.reach;
                    if (dmin > 0) {
                        const Real r = sqrt_(dmin * dmin + p.eps2);
                        const Real tn = p.eta * sqrt_(r * r * r / (p.G * (m[k] + nd.m))) / sqrt_(Real(2));
                        if (tn < t) t = tn;
                    }
                    inter++;
                    node = nd.next;
                } else if (nd.leaf) {
                    for (uint j = nd.first; j < nd.first + nd.count; j++) {
                        if (j == k) continue;
                        const Real ex = x[j] - px, ey = y[j] - py, ez = z[j] - pz;
                        const Real r2 = ex * ex + ey * ey + ez * ez + p.eps2, inv = 1 / sqrt_(r2), s = p.G * m[j] * inv * inv * inv;
                        a0 += ex * s; a1 += ey * s; a2 += ez * s;
                        const Real tp = pairStepRaw(p, ex, ey, ez, vx[j] - vx[k], vy[j] - vy[k], vz[j] - vz[k], m[k] + m[j]);
                        if (tp < t) t = tp;
                    }
                    inter += nd.count - (k >= nd.first && k < nd.first + nd.count);
                    node = nd.next;
                } else {
                    node++;
                }
            }
            const uint i = order[k]; // position in the set
            ax[i] = a0; ay[i] = a1; az[i] = a2; tau[i] = t;
        }
        return inter;
    }
};

} // namespace hhs
