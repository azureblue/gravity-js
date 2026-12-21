# Close encounters: bodies ejected after a close pass

Status: **open** (analysis done, no fix implemented yet).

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
