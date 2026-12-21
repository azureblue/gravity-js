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

// Bump allocator over caller-provided memory, with stack-like release. If it
// runs out, `grow` (optional) may extend it in place (the WebAssembly build
// grows the memory: the arena is the last region of it); otherwise it traps.
struct Arena {
    char* base;
    unsigned long size, used = 0;
    bool (*grow)(Arena&, unsigned long needed) = nullptr;
    template <typename T>
    T* alloc(unsigned long count) {
        const unsigned long bytes = (count * sizeof(T) + 15ul) & ~15ul;
        if (used + bytes > size && !(grow && grow(*this, used + bytes))) __builtin_trap();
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
    // order (ax[k] for body set[k]). Pair steps only matter below `tauNeed` (the
    // integrator only asks whether a body is faster than its level's dt): a
    // body's tau is exact if it is below tauNeed, otherwise some value >= tauNeed
    // (tauNeed = 0: no steps at all).
    // With `targets` (flags in set order), only flagged members get results.
    // Returns interactions computed.
    static double compute(const Bodies<Real>& b, const Params<Real>& p, const uint* set, uint n, Real theta,
                          uint leafSize, Arena& arena, Real* ax, Real* ay, Real* az, Real* tau, Real tauNeed,
                          const unsigned char* targets = nullptr) {
        const unsigned long mark = arena.mark();
        Tree t;
        t.build(b, set, n, leafSize, theta, arena);
        const double inter = p.groupSize > 1 || targets ? t.walkGroups(p, ax, ay, az, tau, arena, tauNeed, targets) : t.walk(b, p, set, ax, ay, az, tau);
        arena.release(mark);
        return inter;
    }

private:
    uint n = 0, nodeCount = 0, leafSize = 8;
    uint *keys, *order;                 // Morton keys and set positions, sorted
    Real *x, *y, *z, *m, *vx, *vy, *vz; // sorted copies
    Real* r = nullptr;                  // sorted radii (Bodies::r), or none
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
        r = b.r ? a.alloc<Real>(n) : nullptr;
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
            if (r) r[k] = b.r[i];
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
        // In the box (m x / m may round outside it): a one-body node's center of mass
        // is then exactly its body's position (see also `apart` in the walks).
        cx = cx < minx ? minx : cx > maxx ? maxx : cx;
        cy = cy < miny ? miny : cy > maxy ? maxy : cy;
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

    // The smallest eta a pair can have with mass product <= mp at distance >= r
    // (energy budget; eta itself without one).
    static Real etaFloor(const Params<Real>& p, Real r, Real mp) {
        if (!(p.budget > 0)) return p.eta;
        const Real arg = p.budget * r / mp;
        return arg < p.eta * p.eta ? sqrt_(arg) : p.eta; // mp = 0: arg inf (or NaN): eta
    }

    static const uint MAX_GROUP = 64;
    static const uint LIST_CAP = 4096; // interaction list entries (stays in cache)

    // Grouped walk: up to groupSize consecutive (Morton-sorted) bodies share one
    // walk (see walkGroup). Groups are independent (each writes only its own
    // members' results), so they run on all threads of `parallel` if set.
    double walkGroups(const Params<Real>& p, Real* ax, Real* ay, Real* az, Real* tau, Arena& arena, Real tauNeed,
                      const unsigned char* targets) {
        const unsigned long mark = arena.mark();
        // Groups: the same aligned runs of sorted (Morton) bodies as for all targets
        // (compact, and stable as the targets change: forces that jump with the
        // grouping cost energy); with `targets`, only groups that hold one.
        const uint G = p.groupSize < MAX_GROUP ? p.groupSize : MAX_GROUP;
        uint* tl = arena.alloc<uint>(n);
        uint nt = 0;
        for (uint g = 0; g < n; g += G) {
            const uint end = g + G < n ? g + G : n;
            bool any = !targets;
            for (uint k = g; k < end && !any; k++) any = targets[order[k]];
            if (any) for (uint k = g; k < end; k++) tl[nt++] = k;
        }
        const uint groups = (nt + G - 1) / G;
        const bool par = parallel.run && parallel.threads > 1 && groups >= 2 * parallel.threads;
        const uint T = par ? parallel.threads : 1;
        struct Job {
            Tree* t; const Params<Real>* p; const uint* tl; uint nt, G;
            Real *ax, *ay, *az, *tau, tauNeed; Real* lists; double* inter;
        } job{this, &p, tl, nt, G, ax, ay, az, tau, tauNeed, arena.alloc<Real>(5ul * LIST_CAP * T), arena.alloc<double>(T)};
        for (uint t = 0; t < T; t++) job.inter[t] = 0;
        auto run = [](void* c, uint group, uint thread) {
            Job& j = *(Job*)c;
            const uint g = group * j.G, gc = g + j.G <= j.nt ? j.G : j.nt - g;
            Real* l = j.lists + 5ul * LIST_CAP * thread;
            j.inter[thread] += j.t->walkGroup(*j.p, j.tl + g, gc, l, l + LIST_CAP, l + 2 * LIST_CAP, l + 3 * LIST_CAP, l + 4 * LIST_CAP,
                                               j.ax, j.ay, j.az, j.tau, j.tauNeed);
        };
        if (par) parallel.run(groups, run, &job);
        else for (uint g = 0; g < groups; g++) run(&job, g, 0);
        double inter = 0;
        for (uint t = 0; t < T; t++) inter += job.inter[t];
        arena.release(mark);
        return inter;
    }

    // One group's walk: tested against the group's bounding box (stricter than a
    // per-body test). Accepted nodes and the bodies of opened leaves go into an
    // interaction list (lx..lm, LIST_CAP entries), evaluated with the group's
    // bodies in the inner loop: contiguous arrays and no reduction across
    // iterations, so compilers vectorize it (SSE/AVX natively, SIMD128 in
    // WebAssembly) without fast-math. Returns interactions computed.
    double walkGroup(const Params<Real>& p, const uint* tlg, uint gc, Real* lx, Real* ly, Real* lz, Real* lm, Real* lr,
                     Real* ax, Real* ay, Real* az, Real* tau, Real tauNeed) {
        Real gx[MAX_GROUP], gy[MAX_GROUP], gz[MAX_GROUP], gm[MAX_GROUP], gvx[MAX_GROUP], gvy[MAX_GROUP], gvz[MAX_GROUP], gr[MAX_GROUP];
        const bool sized = r && p.bodySoft > 0; // pairs of bodies with radii: their own softening
        uint gi[MAX_GROUP];
        Real gax[MAX_GROUP], gay[MAX_GROUP], gaz[MAX_GROUP], gtau[MAX_GROUP];
        const Real big = Real(1e30), invSqrt2 = Real(0.7071067811865476);
        double inter = 0;
        for (uint k = 0; k < gc; k++) {
            const uint s = tlg[k];
            gi[k] = s;
            gx[k] = x[s]; gy[k] = y[s]; gz[k] = z[s]; gm[k] = m[s];
            gvx[k] = vx[s]; gvy[k] = vy[s]; gvz[k] = vz[s];
            gr[k] = sized ? r[s] : 0;
        }
        Real bminx = gx[0], bmaxx = bminx, bminy = gy[0], bmaxy = bminy, bminz = gz[0], bmaxz = bminz, mmax = 0, vmax2 = 0;
        for (uint k = 0; k < gc; k++) {
            bminx = gx[k] < bminx ? gx[k] : bminx; bmaxx = gx[k] > bmaxx ? gx[k] : bmaxx;
            bminy = gy[k] < bminy ? gy[k] : bminy; bmaxy = gy[k] > bmaxy ? gy[k] : bmaxy;
            bminz = gz[k] < bminz ? gz[k] : bminz; bmaxz = gz[k] > bmaxz ? gz[k] : bmaxz;
            mmax = gm[k] > mmax ? gm[k] : mmax;
            const Real v2 = gvx[k] * gvx[k] + gvy[k] * gvy[k] + gvz[k] * gvz[k];
            vmax2 = v2 > vmax2 ? v2 : vmax2;
            gax[k] = gay[k] = gaz[k] = 0;
            gtau[k] = big;
        }
        const Real vmax = sqrt_(vmax2);
        Real nodeTau = big; // free-fall estimate from accepted nodes (for the whole group)
        uint L = 0;

        // Adds the pull of list entries [0, L) on the group's bodies.
        auto flush = [&] {
            for (uint j = 0; j < L; j++) {
                const Real sx = lx[j], sy = ly[j], sz = lz[j], sm = p.G * lm[j], sr = lr[j];
                if (sized && sr > 0) { // a body with a size: pairs with sized members get their own softening
                    for (uint k = 0; k < gc; k++) {
                        const Real dx = sx - gx[k], dy = sy - gy[k], dz = sz - gz[k];
                        const Real r2 = dx * dx + dy * dy + dz * dz + pairEps2(p, sr, gr[k]);
                        const Real inv3 = r2 > 0 ? 1 / (r2 * sqrt_(r2)) : 0;
                        const Real s = sm * inv3;
                        gax[k] += dx * s; gay[k] += dy * s; gaz[k] += dz * s;
                    }
                    continue;
                }
                for (uint k = 0; k < gc; k++) {
                    const Real dx = sx - gx[k], dy = sy - gy[k], dz = sz - gz[k];
                    const Real r2 = dx * dx + dy * dy + dz * dz + p.eps2;
                    const Real inv3 = r2 > 0 ? 1 / (r2 * sqrt_(r2)) : 0; // self (eps = 0): no force
                    const Real s = sm * inv3;
                    gax[k] += dx * s; gay[k] += dy * s; gaz[k] += dz * s;
                }
            }
            inter += double(L) * gc;
            L = 0;
        };

        for (uint node = 0; node < nodeCount;) {
            const TreeNode<Real>& nd = nodes[node];
            Real dx = bminx - nd.cx; dx = nd.cx - bmaxx > dx ? nd.cx - bmaxx : dx; dx = dx > 0 ? dx : 0;
            Real dy = bminy - nd.cy; dy = nd.cy - bmaxy > dy ? nd.cy - bmaxy : dy; dy = dy > 0 ? dy : 0;
            Real dz = bminz - nd.cz; dz = nd.cz - bmaxz > dz ? nd.cz - bmaxz : dz; dz = dz > 0 ? dz : 0;
            const Real d2 = dx * dx + dy * dy + dz * dz;
            // Never a node whose box overlaps the group's: with theta <= 1 the distance
            // test alone excludes those too, up to rounding, and rounding matters: a leaf
            // holding one body has crit 0 and a center of mass (m x / m) that may be one
            // ulp off the body, which would then attract itself (in float, at 20 AU, an
            // ulp is 2e-6: with softening 1e-5, an enormous self-force).
            const bool apart = nd.minx > bmaxx || nd.maxx < bminx || nd.miny > bmaxy || nd.maxy < bminy;
            if (apart && d2 > nd.crit * nd.crit) { // far from the whole group: one mass
                if (L == LIST_CAP) flush();
                lx[L] = nd.cx; ly[L] = nd.cy; lz[L] = nd.cz; lm[L] = nd.m; lr[L] = 0; L++;
                const Real dmin = sqrt_(d2) - nd.reach;
                if (dmin > 0) {
                    const Real r = sqrt_(dmin * dmin + p.eps2);
                    const Real tn = etaFloor(p, r, mmax * nd.m) * sqrt_(r * r * r / (p.G * (mmax + nd.m))) * invSqrt2;
                    nodeTau = tn < nodeTau ? tn : nodeTau;
                }
                node = nd.next;
            } else if (nd.leaf) { // opened leaf: its bodies, with exact pair steps where they can matter
                for (uint j = nd.first; j < nd.first + nd.count; j++) {
                    if (L == LIST_CAP) flush();
                    lx[L] = x[j]; ly[L] = y[j]; lz[L] = z[j]; lm[L] = m[j]; lr[L] = sized ? r[j] : 0; L++;
                    const Real sx = x[j], sy = y[j], sz = z[j], svx = vx[j], svy = vy[j], svz = vz[j], sm = m[j];
                    const Real sr = sized ? r[j] : 0;
                    // Lower bound of j's pair step with any group member: distance to the
                    // group's box, the heaviest member, the fastest possible relative speed
                    // and the symmetrization (at most 1.5x shorter). The relaxed fly-by time
                    // eta r/dv max(1, sqrt(r dv^2 eta / mu)) is never below
                    // eta r sqrt(r eta / mu) (whatever dv) nor below eta r / vmax. If even the
                    // bound is >= tauNeed, j can't make anyone in the group fast: skip the
                    // exact steps for the group (most pairs of light particles).
                    if (tauNeed <= 0) continue;
                    {
                        Real ex = bminx - sx; ex = sx - bmaxx > ex ? sx - bmaxx : ex; ex = ex > 0 ? ex : 0;
                        Real ey = bminy - sy; ey = sy - bmaxy > ey ? sy - bmaxy : ey; ey = ey > 0 ? ey : 0;
                        Real ez = bminz - sz; ez = sz - bmaxz > ez ? sz - bmaxz : ez; ez = ez > 0 ? ez : 0;
                        const Real r2 = ex * ex + ey * ey + ez * ez + p.eps2, r = sqrt_(r2);
                        const Real mu = p.G * (mmax + sm);
                        const Real eta = etaFloor(p, r, mmax * sm); // eta grows with r: r is the lower bound
                        const Real tff = eta * sqrt_(r2 * r / mu) * invSqrt2;
                        const Real vrel = vmax + sqrt_(svx * svx + svy * svy + svz * svz);
                        const Real fbSpeed = vrel > 0 ? eta * r / vrel : big;
                        const Real fbRelaxed = eta * r * sqrt_(r * eta / mu);
                        const Real tfb = fbSpeed > fbRelaxed ? fbSpeed : fbRelaxed;
                        const Real bound = (tff < tfb ? tff : tfb) / Real(1.5);
                        if (bound >= tauNeed) continue;
                    }
#ifdef __clang__
#pragma clang loop vectorize(enable) // clang's WebAssembly cost model otherwise declines (sqrt, division)
#endif
                    for (uint k = 0; k < gc; k++) {
                        const Real t = pairStepBranchless(p, sx - gx[k], sy - gy[k], sz - gz[k],
                                                          svx - gvx[k], svy - gvy[k], svz - gvz[k], gm[k] + sm, gm[k] * sm,
                                                          pairEps2(p, sr, gr[k]));
                        const bool self = j == gi[k];
                        gtau[k] = (!self && t < gtau[k]) ? t : gtau[k];
                    }
                }
                node = nd.next;
            } else {
                node++;
            }
        }
        flush();
        for (uint k = 0; k < gc; k++) {
            const uint i = order[gi[k]]; // position in the set
            ax[i] = gax[k]; ay[i] = gay[k]; az[i] = gaz[k];
            tau[i] = gtau[k] < nodeTau ? gtau[k] : nodeTau;
        }
        return inter;
    }

    // Per-body stackless walk (reference: scalar, one walk per body).
    double walk(const Bodies<Real>&, const Params<Real>& p, const uint*,
                Real* ax, Real* ay, Real* az, Real* tau) {
        double inter = 0;
        for (uint k = 0; k < n; k++) {
            Real a0 = 0, a1 = 0, a2 = 0, t = Real(1e30);
            const Real px = x[k], py = y[k], pz = z[k];
            for (uint node = 0; node < nodeCount;) {
                const TreeNode<Real>& nd = nodes[node];
                const Real dx = nd.cx - px, dy = nd.cy - py, dz = nd.cz - pz;
                const Real d2 = dx * dx + dy * dy + dz * dz;
                const bool apart = px < nd.minx || px > nd.maxx || py < nd.miny || py > nd.maxy; // see walkGroups
                if (apart && d2 > nd.crit * nd.crit) {
                    const Real r2 = d2 + p.eps2, inv = 1 / sqrt_(r2), s = p.G * nd.m * inv * inv * inv;
                    a0 += dx * s; a1 += dy * s; a2 += dz * s;
                    // Free-fall step against the node's mass at its nearest possible body.
                    const Real dmin = sqrt_(d2) - nd.reach;
                    if (dmin > 0) {
                        const Real r = sqrt_(dmin * dmin + p.eps2);
                        const Real tn = etaFloor(p, r, m[k] * nd.m) * sqrt_(r * r * r / (p.G * (m[k] + nd.m))) / sqrt_(Real(2));
                        if (tn < t) t = tn;
                    }
                    inter++;
                    node = nd.next;
                } else if (nd.leaf) {
                    for (uint j = nd.first; j < nd.first + nd.count; j++) {
                        if (j == k) continue;
                        const Real ex = x[j] - px, ey = y[j] - py, ez = z[j] - pz;
                        const Real e2 = r && p.bodySoft > 0 ? pairEps2(p, r[k], r[j]) : p.eps2;
                        const Real r2 = ex * ex + ey * ey + ez * ez + e2, inv = 1 / sqrt_(r2), s = p.G * m[j] * inv * inv * inv;
                        a0 += ex * s; a1 += ey * s; a2 += ez * s;
                        const Real tp = pairStepRaw(p, ex, ey, ez, vx[j] - vx[k], vy[j] - vy[k], vz[j] - vz[k], m[k] + m[j], m[k] * m[j], e2);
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
