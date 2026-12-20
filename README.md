# N-body gravity (WebGPU)

All-pairs O(N²) gravity in a WebGPU compute shader, rendered with WebGPU. No build step.

    python3 -m http.server 8000     # then open http://localhost:8000

Needs a WebGPU browser (Chrome/Edge 113+, recent Firefox/Safari). ES modules need a server, so opening the file directly won't work.

Three pages:
- `index.html`: all-pairs O(N²) (exact; heavy-only mode for huge N).
- `bh.html`: Barnes–Hut O(N log N), fully on the GPU (no CPU tree build).
- `pm.html`: particle-mesh O(N + G² log G): FFT Poisson solver; millions of bodies, forces smoothed below ~2 cells.

## Barnes–Hut (`bh.html`)

Every step runs entirely in compute shaders (`src/bh/shaders.js`):

1. **bounds**: AABB via workgroup reduction + `atomicMax` on order-preserving uint floats
2. **morton**: 32-bit 2D Morton key per body
3. **radix sort**: 8 passes × 4 bits. Blocks of 1024 keys (4 per thread); stable ranks via one packed
   (16 × 16-bit counters) scan, a single-workgroup scan of the digit-major histogram, then scatter
4. **gather**: bodies physically reordered into Morton order (coherent traversal and memory access)
5. **build**: Karras 2012 binary radix tree, one thread per internal node, duplicate keys tie-broken by index
6. **aggregate**: bottom-up mass/center of mass/AABB, one thread per leaf; the second child to arrive
   (atomic flag) computes the parent; child data is exchanged through atomics
7. **escape**: "rope" per node: where to continue once it's done (stackless traversal)
8. **force**: a node is one mass if `|com − p| > size/θ + |com − box center|`; then kick + drift. Traversal modes:
   - *ropes* (default): stackless per-body walk; opened nodes with ≤ 8 bodies are summed directly over their
     contiguous sorted range (leaf buckets)
   - *stack*: per-body walk with a private stack
   - *group*: 64 neighbouring bodies walk together and share an interaction list (Bonsai-style); ~3× more
     accurate at the same θ, but slower on Intel iGPUs (many barriers and shared atomics)

GPU time per step on Intel HD 630 (galaxy, θ = 0.8, ropes): 32K ≈ 5.3 ms, 65K ≈ 10–15 ms, 131K ≈ 28 ms.
At θ = 1.0: 4.1 / 10.0 / 22 ms. All-pairs at 32K is ≈ 134 ms per step.

Measured against exact forces (5000 clustered bodies): mean error 0.38% at θ = 0.5, 0.7% at θ = 0.7.
Over 600 steps of a galaxy collision, the core trajectories match the all-pairs run within ~0.02 units.
Barnes–Hut forces aren't pairwise-symmetric, so total momentum drifts slightly (expected).

## Particle-mesh (`pm.html`)

`src/pm/shaders.js`, per step:

1. **deposit**: cloud-in-cell mass assignment with fixed-point `u32` atomics (WGSL has no float atomics)
2. **FFT solve** on a 2G × 2G zero-padded grid (isolated boundaries, no periodic images):
   row FFTs → tiled transpose → per column: forward FFT × FFT(Green) → inverse FFT → transpose back → inverse
   row FFTs. Each line is one workgroup in shared memory, radix-2² (two stages per barrier). The Green's
   function (softened −1/r) is transformed once and is x/y symmetric, so it never needs transposing.
3. **gradient**: force grid = −∇φ, 4-point central differences
4. **integrate**: CIC interpolation (same weights as deposit), kick + drift

Heavy bodies (cores/star/planets, stored first) stay off the grid: on a grid a point mass pushes itself
depending on its position in the cell. Everyone gets their pull by direct summation (N × heavy).
Bodies outside the grid feel the grid's mass as a point at the box center.

Against direct summation (20K bodies, softening 0.02): rms force error 0.85% at G = 512 (no heavy body),
0.03% when a dominant central mass is handled exactly. Net force / total force ≈ 10⁻⁵–10⁻³.

Intel HD 630, G = 512: 262K bodies ≈ 9.5 ms/step (60 FPS); 1M bodies ≈ 18 ms/step (~35 FPS), where
the atomic mass deposit (≈ 10 ms) is the bottleneck.

## Performance

The stats panel shows the GPU name (warns if it's a software adapter) and per-frame GPU time for
compute vs. render, using timestamp queries.

- **Gravity: All pairs** costs N² per step: the real thing, with disk self-gravity, spiral arms and clumping.
- **Gravity: Heavy only** lets only the heavy bodies (galaxy cores, star, planets; stored first) attract.
  Costs N × H per step, so millions of particles run fine (the classic "restricted" approach used in
  galaxy-collision simulations). Particles still feel the heavies; they just don't pull on anything.
- **Kernel tuning**: workgroup size (64/128/256) and bodies per thread (1/2/4). More bodies per thread
  reuses each shared-memory read, which tends to help Intel/AMD iGPUs. Measure with the GPU compute time.

## Layout

- `src/shaders.js`: WGSL. Tiled gravity kernel (shared-memory tiles of 256 bodies, symplectic Euler), particle billboards, trail fade, HDR tonemap.
- `src/simulation.js`: body buffers (ping-pong positions, in-place velocities), compute dispatch.
- `src/renderer.js`: additive particles into an `rgba16float` target, then tonemapped to the canvas.
- `src/camera2d.js`: orthographic pan/zoom camera.
- `src/presets.js`: initial conditions (G = 1).
- `src/timer.js`: GPU timestamp-query timing.
- `src/bh/`: Barnes–Hut simulation, kernels and page script (reuses the renderer, camera, presets, timer).
- `src/pm/`: particle-mesh simulation, kernels and page script (same reuse).
- `src/main.js`: UI, input, main loop.

## Ready for 3D

Bodies are already `vec4(x, y, z, mass)`, and the gravity kernel is fully 3D. The renderer only takes a
`viewProj` matrix and `projScale = (P00, P11)`, so it works with orthographic or perspective cameras. 3D needs:
a perspective orbit camera with the same interface as `Camera2D`, and presets that fill in z/vz.
