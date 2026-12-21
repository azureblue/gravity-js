# Close encounters: bodies ejected after a close pass

Status: **in progress**. Chosen design: hierarchical Hamiltonian splitting (below, "Chosen design");
step 1 (reference implementation + tests) done.

## The problem

When two massive bodies, for example two suns, attract each other and pass very close, they are
sometimes **ejected**: they fly apart much faster than they approached, sometimes leaving the system
entirely. In reality energy is conserved, so two bodies that fell together from rest can never end up
farther apart than where they started.

### Cause

It is not a division by (almost) zero: softening keeps the force finite. It is the **fixed time step**,
which is far too coarse for the encounter.

Near closest approach the acceleration is huge (up to ~m/ε² with Plummer softening ε) and changes
direction within a tiny fraction of a time unit. A fixed step samples that once or twice: it applies a huge
kick computed at one point, then moves the bodies too far with it. The error almost always adds energy, so
the pair leaves much faster than it arrived (a numerical slingshot). Smaller softening means a larger peak
force and a shorter encounter, so it gets worse: the solar-system scenario (ε = 10⁻⁵) is the most
sensitive.

All pages integrate with the same scheme (kick then drift, i.e. symplectic Euler / leapfrog, one global
fixed `dt`), so every solver (all-pairs, Barnes–Hut, particle-mesh, TreePM, CPU) is affected the same way.

### Experiment

Two 1-solar-mass bodies (G = 1) released at rest 1 unit apart, so they fall head-on, integrated exactly
like the pages do:

```js
function run(eps, dt, tEnd = 3) {
  let x1 = -0.5, x2 = 0.5, v1 = 0, v2 = 0, maxSep = 0;
  const E = () => 0.5 * (v1 * v1 + v2 * v2) - 1 / Math.sqrt((x2 - x1) ** 2 + eps * eps);
  const E0 = E();
  for (let t = 0; t < tEnd; t += dt) {
    const d = x2 - x1, a = d / Math.pow(d * d + eps * eps, 1.5);
    v1 += a * dt; v2 -= a * dt;   // kick
    x1 += v1 * dt; x2 += v2 * dt; // drift
    if (t > 0.6) maxSep = Math.max(maxSep, Math.abs(x2 - x1)); // after the first pass
  }
  return { E0, E1: E(), maxSep };
}
```

| Softening ε | dt | Energy before → after | Max. separation after the pass | Result |
|---|---|---|---|---|
| 0.02 (galaxies) | 0.001 | −1.00 → −0.97 | 1.19 | gained energy (impossible) |
| 0.02 | 0.0002 | −1.00 → −1.00 | 1.00 | correct |
| 0.02 | 0.00005 | −1.00 → −1.00 | 1.00 | correct |
| 0.001 | 0.001 | −1.00 → +17,324 | 583 | **ejected** |
| 10⁻⁵ (solar system) | 0.002 | −1.00 → +229 | 67 | **ejected** |

So the time step needed to resolve an encounter shrinks with how close and how massive the pair is,
and no single fixed `dt` fits both a galaxy and a close pass of two suns.

### Ideas that don't solve it on their own

- **Ignore the interaction when very close.** Softening already does this, smoothly; a hard cutoff only
  adds a jump in the force. It does not help near misses: two suns passing at 10× the cutoff distance
  still need a much smaller step than the default.
- **Physical radii and collisions.** Right for direct hits (two touching suns should merge), but near
  misses just outside each other's radius still get the slingshot.

## How established codes handle it

The approach depends on the kind of system.

### 1. Collisionless systems (galaxies, cosmology): GADGET, Bonsai

Each particle stands for many stars, so a hard two-body encounter is an artifact.

- **Softening** removes the singularity on purpose: it prevents bound particle pairs and large
  deflections that would need very short steps ([GADGET](https://arxiv.org/pdf/astro-ph/0003162)).
- **Individual time steps** per particle, bounded by about √(2ηε/|a|) and discretized in powers of two
  ([GADGET-4](https://arxiv.org/pdf/2010.03567), [OpenGadget3](https://arxiv.org/pdf/2609.17658)).
- The GADGET paper found a criterion based on the **local dynamical time** works best; a newer
  **tidal criterion** does not break down where the acceleration vanishes, e.g. at the center of a
  system ([Grudić & Hopkins 2019](https://arxiv.org/pdf/1910.06349)).

This is the regime of the galaxy scenarios; their softening already does its job.

### 2. Collisional star clusters (real point masses, binaries): Aarseth's NBODY6/7

- **4th-order Hermite** integrator with **individual block time steps** (powers of two).
- Close pairs switch to **Kustaanheimo–Stiefel (KS) regularization**, a coordinate and time
  transformation that removes the 1/r² singularity; small groups use **chain regularization**
  (or algorithmic regularization, AR-chain)
  ([NBODY6 on GPUs](https://arxiv.org/pdf/1205.1222), [Harfst et al.](https://arxiv.org/pdf/0705.2745),
  [review](https://arxiv.org/pdf/1105.1082)).
- The gold standard for exact close encounters, but complex.

### 3. Planetary systems: Mercury, REBOUND

- **Hybrid symplectic integrators**: a fast symplectic (Wisdom–Holman) integrator while bodies are far
  apart, switching to a high-order adaptive integrator when a pair comes within a few (≈ 3) Hill radii:
  Chambers' MERCURY ([1999](https://academic.oup.com/mnras/article/304/4/793/1047461)), REBOUND's
  MERCURIUS ([Rein et al. 2019](https://arxiv.org/pdf/1903.04972),
  [docs](https://rebound.readthedocs.io/en/latest/ipython_examples/HybridIntegrationsWithMercurius/)),
  newer variants like [TRACE](https://arxiv.org/pdf/2405.03800).
- Encounters are rare, so the expensive integrator barely affects the runtime; the REBOUND docs
  recommend a minimum time step so a very close approach cannot stall the run.
- Physical collisions are typically resolved by merging (or bouncing) the bodies.

### Supporting technique: time-symmetric adaptive steps

Varying the step breaks the leapfrog's good long-term energy behaviour. Hut, Makino & McMillan make
any step criterion time-symmetric by using the average of the criterion at the start and the end of the
step ([1995](https://ntrs.nasa.gov/citations/19950050037)). That step is implicit and needs
iteration; cheaper approximations exist ([Pelupessy et al.](https://arxiv.org/pdf/astro-ph/0604371)),
and REBOUND is adopting the time-reversible algorithm of Hernandez & Dehnen
([2023/24](https://arxiv.org/pdf/2401.07113)).

## Options for this project

The "two suns" case is collisional (real point masses) inside scenes that are mostly collisionless.

1. **Global adaptive time step, set by heavy–heavy pairs.** While computing forces, each body records
   the shortest pair time √(d³ / G(m₁+m₂)) over its direct interactions with other heavy bodies
   (stars, planets, black holes, or above 50× the typical mass). The GPU takes the minimum (one atomic
   min); the next step uses η × that, but never more than the slider's `dt`. Sim time is accumulated on
   the GPU, so there is no CPU round trip.
   - Works in every solver: all-pairs computes every pair directly; in Barnes–Hut and TreePM a nearby
     node is always opened, so close encounters are direct body–body interactions; particle-mesh sums
     its heavy bodies directly (light–light forces come from the grid and are smooth anyway).
   - Light particles don't set the step, so galaxies and the solar system keep today's speed.
   - Weakness: one encounter slows the whole system while it lasts.
2. **Hybrid, like MERCURIUS on the GPU.** Everything takes the normal step; heavy bodies in a close
   encounter (within a few Hill radii) are sub-cycled: many small steps under their mutual force, with
   the rest of the system's pull held fixed during the big step. Avoids slowing the rest; more work, but
   only a small kernel for a handful of bodies.
3. **Merging on contact**, using the radii from the body types: mass, momentum and center of mass
   conserved; the result takes the heavier body's type (a black hole wins over a star). Particles and
   debris don't collide. Also caps how close two bodies can get.
4. **KS or chain regularization.** Exact, but complex and aimed at star-cluster binaries; overkill here.

## Recommendation

Start with **1 + 3**: simple, robust, and they fix the ejections in every solver; the stats would show the
current step so slow-downs are visible. Upgrade to **2** if encounters slowing the whole system becomes
a nuisance. Verify with the two-suns test on every page: no ejection, energy conserved through the pass.

## Chosen design: hierarchical Hamiltonian splitting

The options above all single out "heavy" bodies. A general solution instead gives **every body its own time
step, chosen from the dynamics alone**: hierarchical Hamiltonian splitting (HHS), Pelupessy, Jänes &
Portegies Zwart 2012 ([paper](https://arxiv.org/pdf/1205.5668)), the scheme of HUAYNO and of GADGET-4's
hierarchical gravity mode ([GADGET-4](https://arxiv.org/pdf/2010.03567),
[assessment](https://arxiv.org/pdf/2009.06133)); [FROST](https://arxiv.org/pdf/2011.14984) is a 4th-order
CUDA version.

- Every pair gets a time step τᵢⱼ = η · min(free-fall time √(r³/G(mᵢ+mⱼ))/√2, fly-by time r/|vᵢⱼ|), each
  explicitly time-symmetrized: divided by (1 − τ̇/2), where τ̇ is its rate of change along the relative
  motion (shorter while approaching, longer while receding; no iteration).
- To advance a set S by Δt: bodies whose shortest pair step within S is < Δt are *fast*, the rest *slow*.
  Kick every interaction involving a slow body by Δt/2 (both bodies of each pair), drift the slow bodies by
  Δt, advance the fast set by two recursive half steps (where it splits again), kick again by Δt/2. With no
  fast bodies this is the ordinary kick-drift-kick leapfrog.
- Momentum is exact (pairwise kicks), every level is symplectic, and the symmetrized steps keep the energy
  error from drifting. Nothing distinguishes "heavy" bodies: two approaching suns, the Earth–Moon pair or
  a speck of debris diving at the Sun each become a small fast subsystem only while they need it, and only
  their mutual interactions are sub-cycled.

### Step 1: reference implementation and tests (done)

`src/integrator/hhs.hpp`: freestanding C++ (also compiles to WebAssembly), templated on the float type,
direct O(n²) pair sums. `tests/hhs_tests.cpp` (`make -C tests && tests/hhs_tests`, double precision)
compares it with the fixed-step leapfrog the pages use today:

| Scenario | Fixed step (pages today) | HHS, η = 0.01 |
|---|---|---|
| Two suns head-on from rest (ε = 0.001) | energy 40× off, fly apart to 28 (exact ≤ 1); still wrong at a 100× smaller step | 8×10⁻⁵, separation stays ≤ 1 |
| Two suns, one pass at q = 0.01 / 0.001 / 0.0001 AU (ε = 10⁻⁵) | energy 8× / 141× / 10⁵× off (ejected) | 1.5×10⁻⁶ / 3.4×10⁻⁵ / 2.9×10⁻⁴, 3–4× the work |
| Debris diving at a sun, q = 0.01 / 0.001 | ejected | 8×10⁻⁶ / 5×10⁻⁵ |
| Planet on an e = 0.9 orbit, 1000 orbits | 3×10⁻¹² at dt 0.002 | 1.9×10⁻⁶ at a 25× larger base step, half the work |
| Solar system (Sun, planets, Pluto, Moon), 100 years | | same as fixed at the same step; 3×10⁻⁷ at a 25× larger step, Moon stable |
| Plummer cluster, 400 stars, ε = 10⁻⁴, with binaries | wrong at dt 0.01, 0.001 and 0.0001 | 1.7×10⁻⁶, less work than the (failing) dt 0.001 |

Momentum is conserved to machine precision in every case. The accuracy parameter η (`tests/sweep.cpp`):
at 0.03 (HUAYNO's default) the e = 0.9 orbit's error slowly grows (1.3×10⁻⁴ after 10 orbits, 1.8×10⁻³
after 10⁴) and a q = 0.001 pass ends at 10⁻³; at **0.01** the orbit's error stays flat around 2–5×10⁻⁶ over
10⁴ orbits and the pass reaches 3×10⁻⁵, for 2× the work. η = 0.01 is the default.

### Step 2: forces from trees at every level (in progress)

- **Force solver per level.** Each level computes the forces within its set (the whole system at the top,
  a fast set below) with direct sums for small sets and a Barnes–Hut tree built over just that set for
  large ones (`src/integrator/tree.hpp`, Morton-sorted quadtree), as GADGET-4's hierarchical mode does.
  Kicks are accelerations: slow bodies feel the whole set, fast bodies the whole set minus the fast set
  (whose own interactions the recursion integrates). End-of-step forces are reused as the next step's
  start forces, so the outer level costs one tree evaluation per step, like a plain leapfrog. With direct
  sums momentum stays exact; with trees it is as good as the tree.
- **Pair steps from the tree walk.** Direct body–body interactions give exact pair steps; an accepted
  node gives a conservative free-fall estimate (its mass at the nearest point any of its bodies can be).
- **Accuracy is a parameter.** η = 0.01 asks for roughly 600 steps per local free-fall time; a galaxy
  scenario's old fixed step was a visual choice far below that. With η = 0.01, 76% of a galaxy disk's
  particles would be "fast" (2000 particles, ε = 0.02, dt = 0.001); at 0.05, 4%; at 0.1, 1%. So η gets
  per-scenario defaults (strict for planetary systems and clusters, looser for galaxies) and the step
  slider becomes the maximum step.
- **Weak fly-bys are not resolved.** HUAYNO's fly-by time r/|v| was designed for star clusters, where
  every encounter matters. In a self-gravitating disk light softened particles pass each other all the
  time, each deflected by a percent or two, and the criterion made almost all of them fast: profiling a
  5000-particle disk with two suns, *every* fast particle was fast because of another particle's fly-by,
  and the cost grew to 20× a fixed-step tree. A fly-by deflects the relative velocity by about 1/x,
  x = r·|v|²/G(mᵢ+mⱼ); beyond x = 1/η even an unresolved pass changes the orbit by less than η, so the
  fly-by time is relaxed by √(x·η) there. Strong encounters (two suns passing at 0.01: x ≈ 1; cluster
  stars: x ≈ 0.05) are unaffected; debris pairs (astronomical x) never become fast. Afterwards no
  particle was fast because of another particle; the remaining fast bodies are the physical ones (captured
  around the suns, close to the central mass), and the cost was 1.5–3× a fixed-step tree, which ejects
  the suns.

- **Symmetrization fix.** HUAYNO's fly-by symmetrization term contains G(mᵢ+mⱼ)/(r·|v|²), which explodes
  for pairs moving almost together, and the correction was clamped in one direction only, so such pairs'
  (huge, irrelevant) fly-by time could collapse to almost nothing. Now only the shorter of the two raw
  times is symmetrized, and the correction is clamped to [−1, 1] (a factor between 2/3 and 2).

### Faster tree walk

- **Grouped walk** (`walkGroups` in `tree.hpp`, default group size 32). Morton-consecutive bodies share
  one walk, tested against the group's bounding box (stricter than a per-body test); accepted nodes and
  the bodies of opened leaves go into an interaction list evaluated with the group's bodies in the inner
  loop (contiguous arrays, no reduction across iterations), so compilers vectorize it without fast-math.
  Pair steps use a branch-free copy of the criterion (`pairStepBranchless`, identical to `pairStepRaw` on
  10⁶ random pairs).
- **Compiler flags.** GCC only vectorizes `sqrt` without `-fno-math-errno`, only if-converts selects around
  divisions without `-fno-trapping-math`, and vectorizes little at `-O2`; the native tests use
  `-O3 -fno-math-errno -fno-trapping-math` (clang, used for WebAssembly, defaults to both).
- **Where the time went.** 20000 clustered bodies: walking the tree 6 ms, forces (13.4M interactions,
  vectorized, ~2.4 ns each) 32 ms, **pair steps 75 ms**.
- **Pair steps only where they can matter.** The integrator only asks whether a body is faster than its
  level's Δt, so `compute` gets a `tauNeed`. For each opened-leaf body, a conservative lower bound of its
  step with any group member (distance to the group's box, the heaviest member, the fastest possible
  relative speed, the symmetrization's at most 1.5×) skips the exact pair steps for the whole group when it
  is ≥ Δt. 2000 bodies: 15 → 9 ms.

| `tests/tree_check`, 20000 clustered bodies | force error | fast bodies missed (of 13416 with step < 0.001) | time |
|---|---|---|---|
| per-body walk | 5.7×10⁻³ | 35 | 88 ms |
| grouped walk (32) | 1.9×10⁻³ | 2 | 123 ms |

(That test is deliberately extreme: 67% of its bodies are really fast. In a galaxy, where a few percent
are, the skip removes almost all pair steps.) With the grouped walk, test 7 (cluster, trees at every
level) improved from 1.4×10⁻³ to 4.6×10⁻⁴; tests 1–6 are unchanged.

### Step 3: in the browser (`cpu-hhs.html`)

- **Build.** `src/cpu/hhs_wasm.cpp` → `hhs.wasm` (same headers, freestanding clang, SIMD128), in a Web
  Worker that owns the bodies; the page draws the float copies each batch of steps returns. Fixed steps
  stay selectable; η has per-scenario defaults (galaxies 0.05, the solar system 0.01).
- **Mixed precision** (`Integrator<State, Force>`): positions and velocities in double (bodies far from
  the origin; many tiny kicks at deep levels), trees in float (twice the SIMD width), direct sums and the
  per-level acceleration/step arrays in double. Each level gathers its set relative to its first member,
  so separations keep full precision. With double state the WebAssembly build matches the native double
  tests; float trees run at about half the time of double trees.
- **Tree bug (all CPU trees).** A one-body leaf has crit 0, and its center of mass (m·x/m) can round one
  ulp away from the body, which then counted its own leaf as a far mass. In float at 20 AU an ulp is
  2×10⁻⁶; with softening 10⁻⁵ Uranus got a speed of 57 in one kick and the solar system blew up. Nodes
  whose box overlaps the target (group) are never accepted now, and centers of mass are clamped into the
  box (also in `src/cpu/bh.cpp`; the GPU walks evaluate single-body leaves directly and are not affected).
  `1e300` constants became `1e30` (infinite in float; inf × 0 = NaN).
- **Slow-on-fast kicks without subtraction.** The paper kicks a fast body with (set force) − (fast-set
  force). For a tight fast pair those are two huge, nearly equal numbers, and any difference in how they
  were computed (a tree's multipoles vs exact sums, float positions that can't resolve the pair) stays
  as a spurious force multiplied by the coarse level's step. Now the fast members' pull from the slow
  members is computed directly: direct sums over slow sources, or the set's tree with the fast members'
  masses zeroed, walked only by the (unchanged, aligned) groups that hold fast members. This also
  removes the fast-set force computation at every level.

| Plummer cluster (test 7), trees at every level | subtraction | slow-on-fast |
|---|---|---|
| double | 4.4×10⁻⁴ | 9×10⁻⁵ |
| float trees | 2.6×10⁻³ (3×10⁻² before the per-level arrays were double) | 9×10⁻⁵ |

  On galaxies, the collision and the protoplanetary disk the two are equal within the run-to-run scatter
  (geometric means over 6 seeds); single runs differ by up to 10× either way, so comparisons here use
  several seeds. Two variants were tried and dropped: groups made of consecutive fast bodies only (forces
  jump as the fast set changes: 30% worse on the collision), and the full tree with each far node's
  fast part subtracted as a monopole (no better, more work).

  **Test 8** (two suns passing 3 units outside a 20000-body galaxy) looked worse at first, because the
  galaxy's tide changes the suns' orbit energy physically. References: **+5.3×10⁻⁴** from the test itself
  at η = 0.01, θ = 0.2 (32 minutes); +5.5×10⁻⁴ for the two suns alone, with tiny steps and exact sums, in
  the frozen galaxy's field (`tests/suns_ref.cpp`). At the default η = 0.05 the adaptive run gives
  −4.0×10⁻⁴ and fixed steps +3.7×10⁻⁴. That is η, not the trees or the kicks: the same suns around a
  point mass (three bodies, direct sums) give +1.5×10⁻⁴ at η = 0.05, +4.6×10⁻⁴ at 0.02, +4.7×10⁻⁴ at
  0.01, against +4.8×10⁻⁴ converged. η = 0.05 gives a pair of heavy bodies ~40 steps per pass, a
  few percent of their binding energy, more than this small tidal change. Smaller η costs a lot in a
  galaxy (0.02: 4× the time on the collision), because the particles around the core get faster steps
  too. The test now prints the signed change next to the reference.

### Threads

The integrator runs on one worker; the tree walks (96% of a tree pass: the build is 1.2 of 26 ms at
20000 bodies) are split across helpers. The headers call an optional `hhs::parallel` hook (serial when
unset, as in the native tests, which check it with `std::thread`: bit-identical results).
`hhs_threads.wasm` implements it with one shared memory: the job descriptor lives in shared statics,
helpers block on an atomic counter (`memory.atomic.wait32`/`notify`) and take groups one at a time.
Any change of the layout (capacity, thread count) starts over with a new memory, instance and helpers,
since the helpers' stacks are part of it. 16384-body galaxy in Chrome: 47 ms per step on 1 thread, 28 on
2, 22 on 4; results are bit-identical for any thread count. The rest is serial: deep levels' direct sums,
gathers, builds and kicks.

### Energy budget: heavy pairs resolved without a list of heavy bodies

η alone treats very different error budgets the same. A pass with steps η × (the pair's time scale)
gets the pair's energy wrong by about η² × its interaction energy G·mᵢ·mⱼ/r: negligible for a light
particle around a galaxy's core, a large share of everything for two suns. So each pair's η is also
capped:

η_pair = min(η, √(budget · r / (mᵢ·mⱼ))), budget = ε · M²/R

M is the total mass and R the mass-weighted mean distance from the center of mass (G cancels). It is
continuous in the masses: no thresholds, no list of heavy bodies; a body that grows gets finer steps
smoothly. Where the cap is the limit, η_pair grows like √r, which adds ṙ/(2r) to the time scale's rate
of change in the symmetrization. The tree walk's skip bounds use the smallest η_pair a group can have.

**The scale must be fixed**, taken from the initial state (and again when bodies are loaded or added),
not per step. With R per step, two suns alone set R = r/2 themselves, the cap changes with each step's
starting state, and time symmetry breaks: head-on suns got 20× worse (8×10⁻⁵ → 1.7×10⁻³). With a
fixed scale, η_pair is a fixed function of the pair's own separation.

Default ε = 10⁻⁶ (`Params::energyAcc`, the page's ε slider):

| | no budget | ε = 10⁻⁶ |
|---|---|---|
| two suns head-on (test 1) | 8.1×10⁻⁵ | 2.8×10⁻⁸ (20× the steps: the pair is the whole system) |
| two suns passing at q = 10⁻², 10⁻³, 10⁻⁴ (test 2) | 1.5×10⁻⁶, 3.4×10⁻⁵, 2.9×10⁻⁴ | 7×10⁻⁹, 7×10⁻⁹, 7×10⁻¹¹ |
| planet, solar system, debris (tests 3–5) | | unchanged (a dominant star's pairs never reach the cap) |
| cluster (tests 6–7) | 1.6×10⁻⁶; trees 9×10⁻⁵ | 1.2×10⁻⁶; trees 7×10⁻⁵ (5×10⁻⁵ float) |
| suns near a galaxy (test 8), orbit energy vs +5.3×10⁻⁴ | −5.6×10⁻⁴ | +4.9×10⁻⁴; time +4% |
| the same suns around a point mass, vs +4.80×10⁻⁴ | +1.5×10⁻⁴ | +4.79×10⁻⁴ |

On the page: the solar system and the protoplanetary disk are unchanged; galaxies about +1%, the
collision +20% (its cores' close particles), at the same energy drift, which the trees limit there.

(The cold collapse drifts by 1% at θ = 0.5 with any step, fixed or adaptive, and by 0.2% at θ = 0.2:
that is tree error, not time steps.)

### Step 4: on the GPU (`hhs.html`, `src/hhs/`)

The same scheme, entirely on the GPU, nothing read back while stepping.

**Where the work is.** Per-level set sizes measured with the CPU integrator (16K bodies, the page's
η and ε; level 0 is everything):

| scenario | level 1 | 2 | 3 | 4 | 5–6 |
|---|---|---|---|---|---|
| galaxy | ~1270 | ~380 | ~110 | ~50 | |
| collision | ~2250 | ~730 | ~270 | ~110 | ~50 |
| protoplanetary | ~77 | ~20 | ~8 | ~8 | ~64 |
| solar (1024) | ~40 | 2 | | | |
| cold collapse | | | | | |

Sets shrink 3–4× per level, and real scenarios recurse at most ~6 levels (about 50 level steps per base
step). So:

- **Level 0** (all bodies): a Barnes–Hut tree, built with the GPU Barnes–Hut page's kernels (Morton sort,
  Karras radix tree, aggregation, ropes) over level 0 relative to its first member. The walk adds, as on
  the CPU, a free-fall step for accepted nodes (at the nearest their bodies can be) and exact pair steps in
  opened leaves; the slow members' pull on the fast ones comes from the same tree with the fast masses
  zeroed. Below 2048 bodies: direct sums.
- **The next few levels** (hundreds to thousands of bodies): direct sums over the level's members, each
  kernel dispatched with sizes the GPU wrote (indirect dispatch), so an empty level costs next to
  nothing and nothing is read back. Four threads per member, sources through workgroup memory.
- **The rest** (a few hundred bodies at most): one dispatch of a single-workgroup kernel that runs the
  remaining recursion with an explicit stack. How many levels go before it is chosen from the measured
  sizes (the first level of at most 256 bodies).

Levels live on one stack of slots (a level's fast set right after it), with per-level offsets and counts
on the GPU; splits are stable (member order kept) prefix sums.

**State in 64-bit fixed point** (units of 2⁻⁴⁴, range ±2¹⁹): additions are exact integer operations,
which no shader compiler may reorder (double-float tricks rely on exact float rounding, which
compilers are free to optimize away). Kicks add the float increment exactly; the drift multiplies the
64-bit velocity by dt = q·2⁻ˢ (q a 24-bit integer: the step is quantized to that) in integer
arithmetic, so a steady orbit doesn't repeat the same float rounding every step. Forces are float,
relative to each level's first member, as the CPU's float-force build.

**Pair steps only where they matter.** A cheap test without square roots: the free-fall time with the
pair's η is η²r³/2μ squared, the fly-by time is never below ηr/|dv|, the symmetrization shortens by at
most 1.5×. Pairs that fail it can't be below dt, so skipping their exact step changes no split. This
halved the direct-sum cost.

**Tests** (`tests/hhs_gpu.html`, through `serve.py`; `?only=name,...`):

- the drift of a lone body is exact to 2⁻⁴⁵ per step;
- e = 0.9 orbits: the same energy error as the CPU (6.5×10⁻⁶ vs 6.3×10⁻⁶, 9 levels deep);
- the result is the same **bit for bit** whatever the number of separately dispatched levels (every
  kernel sums the same terms in the same order, also with 4 threads per member: four partial sums
  combined in a fixed order, which the single-workgroup kernel computes in one thread), and whatever
  the batching of steps;
- scenarios, 4096 bodies, |ΔE/E|:

| | GPU tree | CPU tree | GPU direct | CPU direct (double) |
|---|---|---|---|---|
| galaxy, 100 steps | 1.7×10⁻⁵ | 1.4×10⁻⁵ | 2.0×10⁻⁶ | 2.0×10⁻⁶ |
| collision, 50 steps | 9.8×10⁻⁶ | 7.7×10⁻⁵ | 1.7×10⁻⁶ | 1.7×10⁻⁶ |
| protoplanetary, 100 steps | 1.9×10⁻⁷ | 1.5×10⁻⁷ | 2.5×10⁻⁷ | 1.0×10⁻¹⁰ |
| solar (1024), 500 steps | 3.6×10⁻⁹ | 5.4×10⁻⁹ | 3.6×10⁻⁹ | 3.2×10⁻⁹ |

(The protoplanetary disk's 10⁻¹⁰ needs double forces; the CPU's float tree is at the GPU's level.)

**Speed** (Intel HD 630, 16K bodies, GPU time per base step): galaxy 11 ms (the CPU page on 4 threads:
22 ms), collision 19 ms, protoplanetary ~14 ms; the solar system (1024) 1.7 ms. At 16K the collision's
time goes mostly to its level 1 (~2500 bodies) by direct sums: a tree there (a build whose sizes come
from the GPU) is the next step. Found on the way: leaf buckets of 1 body walk fastest and are as
accurate; θ = 0.6 instead of 0.5 triples the galaxy's error.

### Next steps

The plan, with designs and tests: [roadmap.md](roadmap.md).


2. (rest) More of the step in parallel: the direct sums of mid-sized sets, gathers and kicks; the
   independent subsets of a level (connected components, as in Jänes et al. 2014) on different threads.
   (Done: the energy budget above resolves heavy pairs without shrinking the light particles' steps.)
3. ~~GPU~~ (done, step 4). Next there: trees for the large fast sets (level 1 of a collision), and the
   long-range part from the particle-mesh.
4. Particle-mesh and TreePM: long-range force on the outer step only.
5. Collisions: bodies merge when they overlap (radius from mass and type), conserving mass, momentum and
   center of mass. This also bounds how deep the recursion can go (two suns can't pass at 10⁻⁴ AU).
6. ~~Keep the fixed-step integrator selectable for comparison.~~ (done on `cpu-hhs.html`)

## Sources

- [GADGET: a code for collisionless and gasdynamical cosmological simulations](https://arxiv.org/pdf/astro-ph/0003162)
- [Simulating cosmic structure formation with the GADGET-4 code](https://arxiv.org/pdf/2010.03567)
- [The OpenGadget3 code for cosmological simulations](https://arxiv.org/pdf/2609.17658)
- [A general-purpose timestep criterion for simulations with gravity (2019)](https://arxiv.org/pdf/1910.06349)
- [Accelerating NBODY6 with graphics processing units](https://arxiv.org/pdf/1205.1222)
- [Long-term evolution of massive black hole binaries III (chain regularization)](https://arxiv.org/pdf/0705.2745)
- [N-body simulations of gravitational dynamics (review)](https://arxiv.org/pdf/1105.1082)
- [Hybrid symplectic integrators for planetary dynamics (Rein et al. 2019)](https://arxiv.org/pdf/1903.04972)
- [REBOUND: hybrid integrations with MERCURIUS](https://rebound.readthedocs.io/en/latest/ipython_examples/HybridIntegrationsWithMercurius/)
- [TRACE: time-reversible astrophysical close encounters (2024)](https://arxiv.org/pdf/2405.03800)
- [Chambers 1999: a hybrid symplectic integrator that permits close encounters](https://academic.oup.com/mnras/article/304/4/793/1047461)
- [Hut, Makino & McMillan 1995: Building a better leapfrog](https://ntrs.nasa.gov/citations/19950050037)
- [A time-symmetric block time-step algorithm for N-body simulations](https://arxiv.org/pdf/astro-ph/0604371)
- [Hernandez & Dehnen: time-reversible adaptive stepping](https://arxiv.org/pdf/2401.07113)
- [Pelupessy, Jänes & Portegies Zwart 2012: N-body integrators with individual time steps from hierarchical splitting](https://arxiv.org/pdf/1205.5668)
- [Jänes, Pelupessy & Portegies Zwart 2014: connected-component method](https://arxiv.org/pdf/1407.7105)
- [FROST: a momentum-conserving CUDA hierarchical fourth-order integrator](https://arxiv.org/pdf/2011.14984)
- [Assessing the hierarchical Hamiltonian splitting integrator for collisionless simulations](https://arxiv.org/pdf/2009.06133)
