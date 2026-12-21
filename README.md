# N-body gravity (WebGPU)

Gravity simulations on the GPU (WebGPU compute shaders) and on the CPU (C++ → WebAssembly SIMD), all
rendered with WebGPU. No build step for the pages (the `.wasm` files are checked in).

    python3 serve.py 8000      # then open http://localhost:8000

`serve.py` sends the cross-origin isolation headers that SharedArrayBuffer needs (the CPU Barnes–Hut
page then shares one memory between its workers) and disables caching, so edited modules and shaders
are always reloaded. A plain `python3 -m http.server` also works; the CPU Barnes–Hut page then copies
positions to its workers instead.

Needs a WebGPU browser (Chrome/Edge 113+, recent Firefox/Safari). ES modules need a server, so opening the file directly won't work.

Nine pages:
- `index.html`: all-pairs O(N²) (exact; heavy-only mode for huge N).
- `bh.html`: Barnes–Hut O(N log N), fully on the GPU (no CPU tree build).
- `pm.html`: particle-mesh O(N + G² log G): FFT Poisson solver; millions of bodies, forces smoothed below ~2 cells.
- `treepm.html`: TreePM: particle-mesh for long range + Barnes–Hut tree for short range (GADGET-style).
- `webgl.html`: all-pairs in WebGL2, for browsers without WebGPU (most phones) and to compare with
  `index.html` (see below).
- `cpu.html`: all-pairs on the CPU: C++ compiled to WebAssembly SIMD, one Web Worker per core (WebGPU only draws).
- `cpu-bh.html`: Barnes–Hut on the CPU, same setup.
- `cpu-hhs.html`: adaptive time steps on the CPU (hierarchical integrator in WebAssembly, double precision), see
  `docs/close-encounters.md`.
- `hhs.html`: the same integrator on the GPU (64-bit fixed-point state, a tree for all bodies, direct sums
  for the fast subsets); tests in `tests/hhs_gpu.html`.

## Adaptive step (the six solver pages)

Close passes of heavy bodies used to fling them out: two suns passing within 0.01 AU take a fixed step that
is 30 times their orbit's time scale, each kick overshoots, and they leave with ten times the energy they came
with. The solver pages (all but the two adaptive ones) now have **Adaptive step** (on by default,
`src/stepcontrol.js`, `src/shaders/step_control.wgsl`):

- Every body takes the same step, chosen anew each step: η = 0.05 times the shortest time scale (free fall
  or fly-by, with softening) of the pairs that matter, at most the Time step slider's value.
- Pairs of planets, stars and black holes always matter. Pairs with a particle or debris (dust, a galaxy's
  stars) are held to an energy budget instead: they get a longer step while a pass at that step stays
  within 10⁻⁵ of the system's energy scale M²/R. So dust doesn't slow anything down, even around a galaxy's
  core, while two suns passing (or a planet thrown at a star) slow the whole simulation for as long as the
  pass lasts. The stats show the current step ("Step  2.79 h (max)", or "(3% of max)" during a pass).
- Only bodies that can matter are compared: every body against a short list of the real bodies and those
  heavy enough to need a shorter step. On the GPU it all stays on the GPU (dt and the sim time live in a
  small buffer; no read-back in the loop), and a step costs no more than before when nothing is close.
- The leapfrog stays second order with a changing step (kick by the mean of the last and the next step).
- Two suns on an e = 0.9 orbit with pericenter 0.01 or 0.001 AU (solar softening): the fixed step ends the
  orbit with 9–12 times the energy, the adaptive step within 1% (all-pairs, Barnes–Hut and particle-mesh).

**Per-body softening** ("Body soft. ×", `physics.bodySoftening`, `src/bodysoftening.js`): a pair of
real bodies (planets, stars, black holes) is softened by the larger body's radius times the slider, never
less than Softening; all other pairs keep Softening. Gravity does weaken inside a body, so two suns passing
through each other pull like overlapping spheres, and the adaptive step during such a pass is bounded by
the bodies' sizes instead of collapsing. The solvers compute every pair with Softening; a small pass after
each step corrects the few real-real pairs (both bodies of a pair, so momentum is conserved), so the force
kernels are unchanged. The radii are the ones the renderer draws (`src/shaders/bodies.wgsl`, twin
`src/bodies.js`). On the adaptive (hierarchical) pages the integrator itself uses the pair softening
(direct sums, tree leaves, pair steps; `pairEps2` in `hhs_core.hpp` and `physics.wgsl`): two suns passing
at 0.001 AU then split their steps 13 levels deep instead of 18, with 3× fewer pair evaluations and an
energy error of 1e-8 instead of 3e-6 (CPU and GPU alike). Merging is not on the adaptive pages yet.

**Merging on contact** ("Merge on contact", `physics.collisions`): planets, stars and black holes closer
than the sum of their radii merge into one body. Masses add, momentum and the center of mass are kept; the
type is the heavier one's, or the higher type if the masses are within 2× (a planet hitting a star stays a
star; anything hitting a black hole becomes one). The absorbed body is left massless and undrawn (type -1)
rather than removed, so buffers and indices stay as they are. Each body joins the heaviest heavier body it
touches; one whose absorber is itself being absorbed waits a step, so pile-ups lose no mass. It runs in the
same pass as the per-body softening (GPU), in JavaScript (CPU pages) and in the step shader (WebGL2).

**Debris and particles merge too** (with "Merge on contact"):
- **Accretion:** a particle or debris body inside a planet, star or black hole (its radius, plus the debris
  body's own) is swallowed by the heaviest such.
- **Coagulation:** debris touching heavier debris is absorbed by the heaviest it touches. A debris body's
  collision radius is "Debris size ×" (`physics.debrisSize`, 100 by default) times its radius at rock density:
  it stands for a swarm of rocks, and at ×1 they would almost never meet. Debris is drawn at that size, so
  what touches looks it; it merges only once the centers are closer than `physics.debrisContact` (0.5) of
  that: the simulations are flat, so every close pass in the plane is a hit, where in a real, thick disk only
  those that also line up in height are. Merged debris stays debris (a planetesimal keeps its collision size, far larger than
  a planet's radius) and is drawn more and more like a planet from 10× the scenario's typical mass to 1000×.
- Particles (a galaxy's stars) never merge with each other.
- Two scenarios are made for it: **Debris disk** (the spiral galaxy's disk as debris around a 1-Sun star) and
  **Cold collapse of debris** (the cold collapse as debris, 1 Sun in all), both in AU, 10 AU across (at unit
  size the debris would overlap from the start). The disk grows planetesimals inside out; the collapse
  coagulates into a handful within years (its clumps are dense whatever the size; Debris size × sets how fast).
- Merged-away bodies stay in the buffers at first (massless, undrawn); once they make up 5% of all (at least
  1024), the state is read back and they are dropped (`src/compact.js`), keeping the order (heavy bodies stay
  first), the sim time and the step. After that they cost nothing. The stats' Bodies line counts the living,
  with the merged in brackets.
- On the GPU a hash grid finds the touching debris (cells 4 × the largest debris radius, a linked list per
  cell built with atomics; `src/shaders/body_softening.wgsl`), whatever the solver, so particle-mesh has it
  too. It costs about 8 ms per step at 262K debris bodies on an Intel HD 630, little at the usual counts.
  The CPU pages do the same in JavaScript, checking debris every 4th step (at 65K bodies the search costs
  about as much as a step). WebGL2 has accretion only (no good way to search neighbors without atomics).
- Masses are single precision on the GPU pages: dust of 1e-9 Suns falling into a Sun (mass 1) is below its
  last digit, so that mass is lost to rounding (the CPU pages keep it).

The adaptive (hierarchical) pages remain the accurate option: there only the bodies in the pass take short
steps, and energy is conserved far better over long runs. Settings: `timeStep` in `src/settings.js`.

## Settings

Every tunable value is in `src/settings.js`: the scenario and its seed, each scenario's time step, softening,
view and η, display, the tools' starting values, and one group per page (body count, θ, grid, threads, the
adaptive integrator's parameters, ...). The panels start from them. Any of them can be overridden in the URL by
its path, e.g.

    cpu-hhs.html?scenario.preset=solar&scenario.seed=7&cpuAdaptive.energyAcc=1e-8
    bh.html?barnesHut.count=131072&barnesHut.theta=0.5&display.trails=true&tools.tool=galaxy

Values are read as the type of the default; unknown paths and values that don't fit are reported in the console.
`scenario.seed` (0: random) makes a run repeatable.

## Adding bodies (all pages)

The tool panel (top right, `src/tools.js`) adds bodies while the simulation runs: (the **Empty** scenario starts with none,
for building a system from scratch):

- **Navigate** (1): drag pans, wheel zooms. Right/middle-drag pans in every tool.
- **Body** (2): press to place, drag to set the velocity vector, release to add. **Like** presets set type
  and mass together (Moon … Jupiter, brown/red dwarf, Sun, blue star, stellar and massive black holes);
  or pick a type and a mass from 10⁻⁹ to 10⁴ solar masses (log slider). Under every mass slider, ☾ ⊕ ♃ ☉
  set the Moon's, Earth's, Jupiter's or the Sun's mass, and a readout gives the mass in familiar units
  ("≈ 95 Earths", "≈ 40 Jupiters", "≈ 0.20 Suns"). Bodies above 50× the typical mass are treated as heavy
  where the solver cares.
- **Brush** (3): paint light bodies while dragging: radius, rate, mass each, velocity (still, thrown along
  the stroke, or swirling around the brush), amount and random jitter.
- **Galaxy** (4): stamp a galaxy (core + exponential disk on circular orbits): bodies, radius, core and
  disk mass, spin direction; drag sets its velocity.

Simulations keep spare capacity (doubling), so adding is a write at the end of the body buffers
(`src/append.js`). Solvers that need heavy bodies first (all-pairs "heavy only", particle-mesh direct
sums) get a new heavy body at index `heavy`; the body there moves to the end. CPU workers get memory for
the capacity and the current count with every step.

## Body types and the solar system

Each body has a type in `vel.w` (every solver carries it along untouched); it only changes drawing
(`src/shaders/particles.wgsl`):

| Type | Drawn as | Radius |
|---|---|---|
| particle | dot colored by speed | fixed |
| debris | small dim speck | fixed |
| planet | disk with limb darkening; rocky / ice giant / gas giant colors by mass | fit through the solar system: rocky ∝ M^0.28, Neptune-like ∝ M^0.55, gas giants ~12 Earth radii |
| star | disk + glow; color by temperature (T ∝ m^0.5, red dwarf → blue giant) | main sequence: ∝ m^0.8 below 1 solar mass, ∝ m^0.57 above |
| black hole | accretion ring around a dark center | ∝ m^(1/3) (the horizon is far below a pixel) |

Radii are physical in AU and solar masses (G = 1), scaled by **Size ×** (×1 = true scale). Bodies smaller
than a few pixels are drawn at a minimum size ∝ radius^(1/3), the same rule for every type, so the drawn
order always follows the real sizes (Sun 11.5 px > Jupiter 5.5 > Saturn 5.2 > Neptune 3.8 > Earth 2.4 >
Mercury 1.8 at point size 1.5), just compressed. The Body and Brush tools have a type; stamped galaxies get a black-hole core.

**Solar system** scenario: the Sun, the 8 planets, Pluto and the Moon from J2000 mean orbital elements
(Kepler's equation → positions and velocities, flattened to the ecliptic), plus asteroid-belt and
Kuiper-belt debris. Units: AU, solar masses, G = 1, so one time unit is 1/(2π) year; sim time is shown in
years. dt = 0.002 (~0.12 days, ~230 steps per lunar orbit), softening 10⁻⁵ AU. Checked over one sidereal
year: Earth returns within 0.004 AU, the Moon stays at 0.0027 AU, Jupiter moves 32.7° (near perihelion).
On the all-pairs page it runs in heavy-only mode (the belts barely weigh anything).

## Barnes–Hut (`bh.html`)

Every step runs entirely in compute shaders (`src/bh/shaders/*.wgsl`):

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
   - *ropes*: stackless per-body walk; opened nodes with ≤ leaf-size bodies are summed directly over their
     contiguous sorted range (leaf buckets)
   - *stack*: per-body walk with a private stack
   - *group*: 64 neighbouring bodies walk together and share an interaction list (Bonsai-style); ~3× more
     accurate at the same θ; many barriers and shared atomics, so its speed varies most between GPUs
   - the page picks among these automatically (see below)

GPU time per step on Intel HD 630 (galaxy, θ = 0.8, ropes): 32K ≈ 5.3 ms, 65K ≈ 10–15 ms, 131K ≈ 28 ms.
At θ = 1.0: 4.1 / 10.0 / 22 ms. All-pairs at 32K is ≈ 134 ms per step.

Measured against exact forces (5000 clustered bodies): mean error 0.38% at θ = 0.5, 0.7% at θ = 0.7.
Over 600 steps of a galaxy collision, the core trajectories match the all-pairs run within ~0.02 units.
Barnes–Hut forces aren't pairwise-symmetric, so total momentum drifts slightly (expected).

## Particle-mesh (`pm.html`)

`src/pm/shaders/pm.wgsl`, per step:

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

## TreePM (`treepm.html`)

Gravity is split at scale r_s = max(1.25 cells, 2.8ε / 5), u = r / 2r_s:

- **long range** (`src/pm`, rs > 0): Green's function −erf(u)/r (smooth, unsoftened), divided by the CIC
  window W(k)² in Fourier space (deconvolution; safe because the long-range kernel vanishes near Nyquist)
- **short range** (`src/treepm/shaders/short_range.wgsl`): Barnes–Hut rope walk over the same tree with
  a = m d (spline(r) − L(r)), where spline is GADGET-2's cubic-spline softening (exactly Newtonian beyond
  2.8ε, ε = slider value as Plummer-equivalent) and L(r) = (erf u − 2u/√π e^{−u²})/r³ is the grid's part,
  tabulated in r² and copied to shared memory. Nodes whose bodies are all beyond r_cut = 5 r_s are skipped.

Things that mattered (found while testing on an Intel HD 630, but not specific to it):
- splitting the *softened* potential (−erf/√(r²+ε²)) is wrong: its long part is repulsive at small r;
  split 1/r and soften only the short part, with a compact-support softening
- tabulate only the smooth long-range factor; computing the steep 1/r³ part from a table is inaccurate
- particles are Morton-sorted for the tree, which made the CIC deposit 5× slower (atomic contention);
  the deposit visits bodies in a scrambled order (odd multiplier mod 2^k)
- dynamic indexing into a uniform array was slow (the table is copied to shared memory instead)

Accuracy vs spline-softened direct sums (20K clustered bodies, ε = 0.02, grid 256): rms force error
0.75% at θ = 0.6, 2% at θ = 0.8, 2.6% at θ = 1.0, about a third of plain Barnes–Hut at the same θ
(2.1% at θ = 0.6). With a dominant central mass: ~0.9% (≤ 0.2% with r_s = 2 cells).

Speed vs Barnes–Hut at equal accuracy (GPU ms/step): ~2% error: BH 12.5 / TreePM 15.3 (65K),
53 / 63 (262K); ~1% error: BH 27 / TreePM 17 (65K), 126 / 72 (262K).

## WebGL2 all-pairs (`webgl.html`)

The same all-pairs physics without compute shaders, the GPGPU way (`src/webgl/`):
- The state lives in float textures (RGBA32F, 256 bodies per row): positions + masses, velocities + types.
- A step is one full-screen draw into the other pair of textures (ping-pong, two render targets): one
  fragment per body loops over every body with `texelFetch` and writes its new position and velocity.
  No shared memory, so it leans on the texture cache.
- Drawing is the WebGPU renderer ported to WebGL2 (instanced quads into a half-float target, trails,
  tonemap), so bodies look the same.
- Needs `EXT_color_buffer_float` (render to float textures): offered by current phones and desktops.
- Auto steps uses `EXT_disjoint_timer_query_webgl2` where offered (stats: Step cost); phones usually
  don't offer it, so steps are then added while the frame rate holds.
- Fixed time step: the adaptive step chooses dt on the GPU with compute shaders.

Against WebGPU on the same GPU (Intel HD 630, galaxy): 4096 bodies, both at the 4 steps/frame limit;
16384 bodies, 9.1 G interactions/s in WebGL2 against 9.5 G/s with WebGPU's tiled compute kernel.
Compare with the stats' Interactions line on both pages.

On phones (all pages): the panels start hidden on narrow screens, the ☰ button shows them (one at a
time), and two fingers pinch to zoom and pan.

## CPU all-pairs (`cpu.html`)

`src/cpu/nbody.cpp`: freestanding C++ (no libc) compiled with clang to wasm32 + SIMD128, built with
`make -C src/cpu` (same flags as test-world's mesher; the compiled `nbody.wasm` is checked in). SIMD uses clang
vector extensions (`vector_size(16)` and `__builtin_wasm_sqrt_f32x4`), since a freestanding toolchain
has no `wasm_simd128.h`. Positions are turned into x/y/z/m arrays so 4 sources share one vector; each
pass over the sources serves 2 targets. Same physics as the GPU page (Plummer softening, symplectic Euler).

Each Web Worker owns a slice of the bodies (velocities stay in its WebAssembly memory) and computes it
against all n per step; positions are copied to the workers each step (no SharedArrayBuffer, which needs
cross-origin isolation headers). Stepping and drawing are decoupled, so drawing stays at 60 FPS.

i7-7700 (4 cores / 8 threads), 8K bodies: 1.09 G interactions/s on 1 thread, 3.9 on 8 threads,
vs ~8 G/s for the GPU all-pairs kernel on its HD 630. The kernel computes m / r³ as one divide
(`m / (r² · √r²)`: sqrt + mul + div instead of div + sqrt + 4 muls), +24% over the first version.

## CPU Barnes–Hut (`cpu-bh.html`)

`src/cpu/bh.cpp` (same freestanding wasm build; `make -C src/cpu`), designed for CPUs rather than ported
from the GPU version:

- `build()`: bounds → 32-bit Morton keys → LSD radix sort (4 × 8 bits) → quadtree built top-down on the
  sorted key ranges (single-child chains skipped, leaves of ≤ `leaf` bodies), nodes in depth-first order
  with a skip pointer for stackless walks. Every worker builds the whole tree (no shared memory).
- `forces()`: the worker's range of sorted bodies, in groups of `group` nearby bodies; one walk per group
  (opening test against the group's box) fills an interaction list (64 KiB, stays in cache), evaluated
  with the all-pairs SIMD kernel (`simd.hpp`). Workers return accelerations; the main thread integrates.
- leaf and group sizes are autotuned from the workers' timings.

Two ways to run the workers:
- **Shared memory** (cross-origin isolated, e.g. `serve.py`): `bh_shared.wasm` (`-matomics -mbulk-memory`,
  `--shared-memory`) on one `WebAssembly.Memory` shared by all workers (`bh_shared.js`). Worker 0 builds
  the tree once and releases the others through an `Atomics` barrier; each worker computes its bodies and
  integrates them in place (forces read only the sorted copies, so this is race-free). Per-thread state
  (interaction list, group accumulators) lives in a context passed by pointer, and every worker sets its
  own `__stack_pointer` (all instances would otherwise share one stack). Nothing is copied; the main
  thread draws straight from the shared memory. Verified bit-identical to the single-threaded build.
- **Copying** (no isolation): every worker gets its own memory and a copy of the positions each step,
  and builds the whole tree itself.

Against exact forces (5K clustered bodies): rms error 0.29% at θ = 0.6, 0.49% at θ = 0.8, 0.66% at θ = 1.0,
about half of the GPU per-body walk at the same θ (the group test is conservative).

SIMD is used where the work is regular: bounds (a body is one vector), Morton keys (4 bodies at a time,
bit interleaving with vector shifts), 4×4 transposes into the sorted x/y/z/m arrays, copying opened leaves
into the interaction list, and the evaluation kernel. The tree walk itself is scalar: a compact 32-byte
walk record helped a little, a branch-free version did not.

Single thread, 65K bodies, θ = 0.8: tree ~2.5 ms; forces ~25–28 ms, of which ~7–10 ms is the walk.
With 8 threads (i7-7700), per step wall clock: copying ~18 ms (tree 5.5 built by every worker, forces
8.3, ~4 ms copies and messaging); shared memory ~11 ms (tree 3.0 built once, forces 7.6). For comparison,
the GPU page on the HD 630 takes ~12–16 ms (θ = 0.8, ~0.9% error vs ~0.5% here).

## Portability and autotuning

Nothing is tuned for one GPU. Kernel variants whose relative speed depends on the hardware are measured
on the running simulation (`src/autotune.js`): for the first frames each frame uses the next variant, its
GPU time comes from timestamp queries, and the fastest is kept (retuned when body count, mode or θ change).
Every variant computes a valid step, so tuning costs nothing. Without timestamp queries a middle-of-the-road
default is used.

- all-pairs: workgroup size {64, 128, 256} × bodies per thread {1, 2, 4} (default 256 × 1)
- Barnes–Hut: ropes with leaf buckets {1, 4, 8, 16}, per-body stack, per-group (default ropes, leaf 8)
- TreePM: short-range leaf buckets {1, 2, 4, 8, 16} (default 4)

All kernels fit WebGPU's default limits (≤ 8 storage buffers per stage, ≤ 16 KiB workgroup memory, ≤ 256
invocations), so no adapter-specific limits are requested apart from buffer sizes.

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

- `src/shaders/*.wgsl`: all-pairs gravity kernel (shared-memory tiles, symplectic Euler), particle billboards, trail fade, HDR tonemap.
- `src/wgsl.js`: loads `.wgsl` files: `#include "file.wgsl"` for shared parts, and `withConsts()` prepends values chosen
  in JavaScript (workgroup sizes, grid size, kernel variant) as WGSL constants.
- `src/simulation.js`: body buffers (ping-pong positions, in-place velocities), compute dispatch.
- `src/renderer.js`: additive particles into an `rgba16float` target, then tonemapped to the canvas.
- `src/camera2d.js`: orthographic pan/zoom camera.
- `src/settings.js`: all tunable values, with URL overrides.
- `src/stepcontrol.js` + `src/shaders/step_control.wgsl`: the adaptive global step (GPU and CPU versions);
  `src/shaders/step.wgsl`: the solvers' view of it (this step's dt and kick).
- `src/units.js`: real units. The solvers use G = 1; each scenario says what 1 is: planetary systems
  1 AU and 1 Sun (time unit 58 days), galaxies 10 kpc and 50 Myr (so 8.9×10¹⁰ Suns), the cold collapse
  10 pc and 1 Myr (2.2×10⁵ Suns). Times, lengths, speeds and masses are shown in them, with a scale bar;
  the tools' masses are real (a Sun weighs a Sun in any scenario).
- `src/nav.js`: the Simulation drop-down (switches page, keeping the scenario and the URL's settings), and
  the panels button on phones.
- `src/webgl/`: the WebGL2 all-pairs page (simulation in float textures, renderer, page script).
- `src/help.js`: the panel's tooltips (every control, button and stats line; texts that differ by page are keyed by page).
- `src/presets.js`: initial conditions (G = 1).
- `src/timer.js`: GPU timestamp-query timing.
- `src/bh/`: Barnes–Hut simulation, kernels and page script (reuses the renderer, camera, presets, timer).
- `src/pm/`: particle-mesh simulation, kernels and page script (same reuse).
- `src/treepm/`: TreePM short-range kernel, simulation (composes `src/bh` and `src/pm`) and page script.
- `src/cpu/`: C++ kernels (`nbody.cpp`, `bh.cpp`, shared `simd.hpp`) + Makefile, Web Workers, page scripts;
  `bh_shared.js` + `bh_shared_worker.js`: the shared-memory mode.
- `serve.py`: static server with cross-origin isolation and no caching.
- `docs/roadmap.md`: what comes next (collisions, GPU trees for the fast sets, 3D, ...).
- `docs/close-encounters.md`: why close passes eject bodies, how established codes handle it, and the chosen
  design (hierarchical Hamiltonian splitting) with its test results.
- `src/hhs/`: the hierarchical integrator on the GPU (`simulation.js`: buffers and the schedule; `shaders/`:
  fixed-point state, level kernels, the single-workgroup kernel for the deep levels, level 0's tree walk);
  `tests/hhs_gpu.html`: its tests against `src/cpu/hhs.wasm`.
- `src/integrator/hhs.hpp`: reference implementation of the hierarchical integrator (freestanding C++);
  `tests/`: native tests against the fixed-step leapfrog (`make -C tests && tests/hhs_tests`).
- `src/main.js`: UI, input, main loop.
- `src/tools.js`: pan/zoom and the tools for adding bodies; `src/append.js`: growing GPU body buffers.

## Ready for 3D

Bodies are already `vec4(x, y, z, mass)`, and the gravity kernel is fully 3D. The renderer only takes a
`viewProj` matrix and `projScale = (P00, P11)`, so it works with orthographic or perspective cameras. 3D needs:
a perspective orbit camera with the same interface as `Camera2D`, and presets that fill in z/vz.
