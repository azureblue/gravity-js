# N-body gravity (WebGPU)

All-pairs O(N²) gravity in a WebGPU compute shader, rendered with WebGPU. No build step.

    python3 -m http.server 8000     # then open http://localhost:8000

Needs a WebGPU browser (Chrome/Edge 113+, recent Firefox/Safari). ES modules need a server, so opening the file directly won't work.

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
- `src/main.js`: UI, input, main loop.

## Ready for 3D

Bodies are already `vec4(x, y, z, mass)`, and the gravity kernel is fully 3D. The renderer only takes a
`viewProj` matrix and `projScale = (P00, P11)`, so it works with orthographic or perspective cameras. 3D needs:
a perspective orbit camera with the same interface as `Camera2D`, and presets that fill in z/vz.
