// Barnes–Hut constants shared by JavaScript (dispatch sizes, buffer layout) and
// WGSL (prepended to every kernel in shaders/ by withConsts). Kernels: shaders/*.wgsl.
//
// A fully-GPU Barnes–Hut step (2D, 32-bit Morton codes).
//
// Per step:
//   bounds    -> AABB of all bodies (workgroup reduce + atomics on order-preserving uint floats)
//   morton    -> 32-bit Morton key per body, value = body index
//   sort x8   -> LSD radix sort, 4 bits per pass: local rank + block histogram, scan, scatter
//   gather    -> reorder pos/vel into Morton order (coherent traversal + memory access)
//   build     -> Karras 2012 binary radix tree over the sorted keys (one thread per internal node)
//   aggregate -> bottom-up mass / center of mass / AABB (one thread per leaf, atomic flags)
//   force     -> per-body stack traversal with the opening test, then kick + drift
//
// Tree node numbering: internal nodes 0..n-2 (0 is the root), leaf k is n-1+k.
// Body layout as in the all-pairs page: pos = (x, y, z, mass), vel = (vx, vy, vz, w)
// where w is carried along untouched (a stable id is handy for debugging).

export const WG = 256; // workgroup size for the bulk kernels
export const FORCE_WG = 64; // traversal is divergent: smaller groups waste less
export const RADIX_BITS = 4;
export const RADIX_PASSES = 32 / RADIX_BITS;
export const NODE_ATOMIC_STRIDE = 10; // com.xyz, mass, min.xyz, max.xyz
export const STACK_SIZE = 64;
export const SORT_KPT = 4; // keys per thread in the radix sort
export const SORT_BLOCK = WG * SORT_KPT;
export const END = 0xffffffff; // rope terminator
export const GROUP_STACK_CAP = 1536;
export const GROUP_LIST_CAP = 384;

// Values every kernel can use as WGSL constants.
export const WGSL_CONSTS = {
  WG, FORCE_WG, SORT_KPT, SORT_BLOCK, STACK_SIZE, END, NODE_ATOMIC_STRIDE, GROUP_STACK_CAP, GROUP_LIST_CAP,
};
