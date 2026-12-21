# Roadmap

What comes next, in the order proposed. Each item: why, the design, how it is tested, and what is
still open. Background on the adaptive integrator: [close-encounters.md](close-encounters.md).

## Where things stand

- Nine pages:
  - solvers on the GPU (all pairs, Barnes–Hut, particle-mesh, TreePM)
  - all pairs in WebGL2, for phones and browsers without WebGPU (fixed step)
  - solvers on the CPU (all pairs, Barnes–Hut)
  - the solvers take one global step for all bodies, shortened while real bodies (planets, stars,
    black holes) pass close (adaptive step, `src/stepcontrol.js`; dust is held to an energy budget and
    doesn't shorten it)
  - the adaptive integrator (hierarchical Hamiltonian splitting) on the CPU (`cpu-hhs.html`) and on
    the GPU (`hhs.html`)
- The adaptive integrator:
  - resolves close passes without slowing everything else down
  - has an energy budget that gives heavy pairs fine steps without a list of heavy bodies
  - on the GPU: matches the CPU's accuracy and runs about twice as fast as the CPU on 4 threads
    (galaxy, 16K bodies: 11 ms against 22 ms per step on an Intel HD 630)
- Every setting is in `src/settings.js`, and can be overridden in the URL.

## 1. Collisions: bodies merge when they touch

**Done on the solver pages** (all pairs, Barnes–Hut, particle-mesh, TreePM, CPU, WebGL2): see the README,
"Merging on contact", and `src/shaders/body_softening.wgsl`. Real pairs there are also softened by their
radii. What follows is the design for the adaptive (hierarchical) pages, still open.

### On the adaptive pages

**Why.**
- Point masses can pass arbitrarily close. Two suns passing at 10⁻⁴ AU (100 times closer than their
  radii allow) take the recursion 28 levels deep, and the result is not physical either.
- Merging bounds the recursion depth by the bodies' sizes, and makes the tools behave as expected: a
  planet thrown into a star disappears into it.

**Which bodies.**
- Only bodies with a physical size:
  - planets and stars: the radius the renderer already uses, `particles.wgsl`
    (`planetRadius`, `starRadius`)
  - black holes: a capture radius, see the open questions
- Particles and debris never merge. In a galaxy a particle stands for many stars, and the simulation is
  meant to be collisionless.
- The radius functions move to one place (a WGSL include and a JS twin), so drawing and collisions
  can't disagree. `sizeScale` stays drawing-only.

**On the solver pages** (the global adaptive step), contact is found where the step is chosen: the
pairs kernel already compares every body with the list of real and heavy bodies
(`step_control.wgsl`), so it can flag overlapping pairs for a merge pass before the step. Merging also
bounds how far the global step can drop (the minimum is now a share of the slider, 10⁻⁵, below which a
pass is simply under-resolved).

**Detection** (the adaptive pages).
- A pair can only touch if its pair step is tiny. A touching pair is therefore always fast at every
  level, and ends up together in the deepest set.
- So detection costs nothing extra: wherever exact pair steps are computed (direct sums, opened tree
  leaves), also test r < Rᵢ + Rⱼ. Radii come from mass and type, which the kernels can read
  (type: `vel.w` on the GPU, `W[]` in WebAssembly).

**Merging.**
- When to merge: immediately, at the level where the overlap is found, before the level's next kick.
  Waiting for the end of the base step would let a fast pass go through and out again.
- The merged body is in place of the heavier one:
  - mass m₁ + m₂
  - position at the centre of mass, velocity from momentum conservation
  - type of the heavier one, or the higher type if their masses are within 2×. A planet hitting a star
    stays a star; two stars become a star; anything hitting a hole becomes a hole.
- The lighter one becomes dead:
  - mass 0
  - never fast: τ = ∞, so it drops out of the sets below
  - not drawn
- Dead bodies are compacted away between base steps:
  - **CPU:** directly.
  - **GPU:** a stable-compaction kernel. The page learns the new count from the asynchronous stats
    read-back. Until then dead bodies stay in the buffers and draw nothing.
- Only one merge per body per level step. Three-way pile-ups resolve over consecutive level steps.

**Energy.**
- A merger is inelastic: the relative kinetic energy μv²/2 and the pair's potential are lost.
- Each merger records the energy it removes, so the page's drift display stays meaningful:
  - **GPU:** an atomic float-as-fixed accumulator in the stats buffer
  - **CPU:** a double in `Stats`
- The page shows "energy drift" and "merged away" separately.

**Time symmetry and the energy budget.**
- Merging is irreversible. That's correct physics, and it only happens at contact.
- The energy-budget scale M²/R stays fixed. Mass is conserved; R changes a little, which doesn't
  matter.

**Tests.**
- Two stars head-on from rest:
  - they merge once, at the right separation
  - momentum and the centre of mass are conserved to rounding
  - the recorded loss equals the energy change
  - the CPU and the GPU agree
- A planet on a grazing orbit (periastron just above Rᵢ + Rⱼ) never merges; just below, it merges at
  the first periastron.
- Test 2 of `tests/hhs_tests` (two suns at q = 10⁻⁴) with merging: depth bounded at about 14 instead of 28.
- A galaxy: no mergers at all (particles only).

**Open questions.**
- **Black holes:** the event horizon (2Gm/c² ≈ 2×10⁻⁸ m AU) is far below any softening. A capture
  radius of a few Schwarzschild radii is physical; the tidal-disruption radius for stars,
  R★(M/m★)^(1/3), is what makes stars disappear into a hole. Proposal: holes capture anything within
  their tidal-disruption radius of it.
- **Softening:** with softening larger than the radii (galaxies: 0.02 against 10⁻³ AU suns), bodies
  never get close enough to touch, which is fine. With softening at the radius scale (solar system:
  10⁻⁵ AU, about 1500 km, against Earth's 4×10⁻⁵ AU), contact happens before softening matters. No
  change needed.
- **Toggle:** collisions on by default, with a setting `physics.collisions` to turn them off for
  comparison.

Size: medium. It touches `hhs_core.hpp` / `hhs.hpp`, the WebAssembly exports, the GPU kernels (direct
sums, tree leaves, deep kernel, compaction) and both pages.

## 2. GPU: trees for the large fast sets

**Why.** At 16K bodies the collision's first fast level holds ~2500 bodies, and its direct sums take
8.5 of its 19 ms per step. A tree would need ~300 interactions per body instead of 2500.

**Design.**
- The tree build (`src/bh`: bounds, Morton sort, radix tree, aggregation, ropes) takes its size from a
  uniform written in JS. Level sizes live on the GPU, so the build needs a variant that:
  - reads `n` from the control buffer
  - dispatches indirectly, with sizes written by `split_top`
  - sizes its block counts (sort blocks, internal nodes) for the level's capacity rather than for `n`
- Use it for a level when that level dispatches separately and was large at the last stats read-back
  (above ~1024): the read-back only decides which kernels to encode; the sizes still come from the GPU.
  A level that has meanwhile shrunk still works (a tree over few bodies); it's just not the fastest
  choice for one frame.
- Its slow-on-fast pull: the masked tree, as level 0 does.

**Tests.**
- Agreement with direct sums: force error, and energy drift on the collision.
- Bit-identity still holds for levels that use direct sums.
- Speed: collision 16K expected around 10 ms per step (now 19).

Size: medium. Mostly plumbing around existing kernels.

## 3. GPU: a faster level-0 walk

**Why.** Level 0's walk is the largest single cost on galaxies: 3.4–4 ms at 16K bodies, per body,
along the ropes.

**Options.**
- **Grouped walk** (as on the CPU): one walk for a group of nearby bodies, tested against the group's
  box. It's more accurate at the same θ. On the Barnes–Hut page it was slower than per-body ropes on
  the HD 630, but it's worth measuring here: pair-step bounds per group are cheaper.
- **Autotuning:** pick between the walks, as the Barnes–Hut page does.

Size: small to medium; mostly measurement.

## 4. Adaptive steps at millions of bodies: long range from the particle mesh

**Why.** The particle-mesh pages run millions of bodies, but with one step for all. GADGET's approach:
- the long-range force from the mesh, on the outer step only
- the short-range part (TreePM's split) through the hierarchical integrator

That brings adaptive steps to the PM pages' scale.

**Design.**
- Level 0's force = mesh long range + tree short range (as `treepm.html`).
- The levels below use only the short-range part. The long-range force changes slowly, so splitting it
  off at level 0 is the standard choice.

Size: large. Two existing solvers to combine, and the force split to validate.

## 5. 3D

Everything is already vec4 and z is integrated everywhere. Missing:
- 3D Morton codes in the tree builds (30-bit keys, or 63-bit as two words)
- 3D scenarios (disks with thickness, a spherical cluster)
- a camera that can rotate

The CPU trees are already 3D.

Size: medium.

## 6. Smaller items

- **Deep-level precision on the GPU.** The protoplanetary disk reaches 10⁻¹⁰ energy error with the
  CPU's double-precision direct sums and 2×10⁻⁷ with float sums (the GPU, and the CPU's float tree).
  Compensated (Kahan) sums, or double-float forces at the deep levels only, would close most of that
  gap. The deep sets are small, so the cost is small.
- **More CPU threads.** Still on one thread in `cpu-hhs.html`: the direct sums of mid-sized sets,
  gathers and kicks, and independent subsets of a level (connected components, Jänes et al. 2014).
- **Cold collapse.** It drifts 1% at θ = 0.5, from tree error, not from time steps. A smaller default θ
  for that scenario (0.2 gives 0.2%, at twice the cost), or a per-scenario θ in the settings.

## Order

1. Collisions: the most visible gain, and it bounds the worst cases of everything after it.
2. GPU trees for large fast sets: the largest remaining speed-up on the GPU page.
3. Level-0 walk: measure first.
4. Then, by interest: 3D, the particle-mesh long range, the smaller items.
