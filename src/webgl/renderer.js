import { program, FULLSCREEN_VS, W } from './simulation.js';
import { Settings } from '../settings.js';

// The WebGPU renderer (src/renderer.js, shaders/particles.wgsl) in WebGL2: bodies as
// instanced quads drawn additively into an HDR (half-float) texture, optional fading
// trails, then an exponential tonemap to the canvas. The body look is the same:
// see particles.wgsl for what each type means.

const PARTICLES_VS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D posTex;
uniform sampler2D velTex;
uniform mat4 viewProj;
uniform vec2 projScale;
uniform vec2 viewport;
uniform float radius, minPixels, brightness, speedScale, massRef, sizeScale, massUnit, lengthUnit, debrisSize;
out vec2 uv;
out vec3 color;
flat out int kind;
flat out float grown;

const float EARTH_MASS = 3.0035e-6;
const float EARTH_RADIUS = 4.2635e-5;
const float SUN_RADIUS = 4.6505e-3;
const float HOLE_EXTENT = 2.2;

vec3 palette(float t) {
  vec3 slow = vec3(0.25, 0.45, 1.0), mid = vec3(0.85, 0.80, 1.0), fast = vec3(1.0, 0.62, 0.28);
  return t < 0.5 ? mix(slow, mid, t * 2.0) : mix(mid, fast, t * 2.0 - 1.0);
}
float hash(uint i) {
  uint x = i * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return float((x >> 22u) ^ x) / 4294967295.0;
}
vec3 planetColor(float m, uint id) {
  float v = hash(id) * 0.25 - 0.125;
  float earths = m / EARTH_MASS;
  if (earths < 3.0) return vec3(0.62 + v, 0.6, 0.62 - v);
  if (earths < 50.0) return vec3(0.45, 0.72 + v, 0.95);
  return vec3(0.92, 0.76 + v, 0.55 - v);
}
float planetRadius(float earths) {
  return earths <= 2.0 ? pow(earths, 0.28) : 1.214 * pow(min(earths, 130.0) / 2.0, 0.55);
}
float starRadius(float m) { return m < 1.0 ? pow(m, 0.8) : pow(m, 0.57); }
float minRadiusPx(float r) { return minPixels * 1.6 * clamp(pow(r / EARTH_RADIUS, 1.0 / 3.0), 0.5, 8.0); }
vec3 starColor(float m) {
  float t = clamp(0.5 * log2(max(m, 1e-6)) / 2.0 + 0.5, 0.0, 1.0);
  vec3 red = vec3(1.0, 0.45, 0.2), sun = vec3(1.0, 0.92, 0.78), blue = vec3(0.62, 0.74, 1.0);
  return t < 0.5 ? mix(red, sun, t * 2.0) : mix(sun, blue, t * 2.0 - 1.0);
}

void main() {
  int vi = gl_VertexID, ii = gl_InstanceID;
  vec2 corner = vec2(float(vi & 1), float(vi >> 1)) * 2.0 - 1.0;
  ivec2 at = ivec2(ii % ${W}, ii / ${W});
  vec4 p = texelFetch(posTex, at, 0);
  vec4 v4 = texelFetch(velTex, at, 0);
  kind = int(clamp(v4.w, 0.0, 4.0) + 0.5);
  float m = max(p.w, 1e-30);
  float mSun = m * massUnit;
  float toWorld = sizeScale / lengthUnit;
  float worldR = radius, minPx = minPixels, extent = 1.0;
  grown = 0.0;
  if (kind == 1) { // debris: at its collision size, looking more like a planet as it grows (particles.wgsl)
    grown = clamp((log2(m / massRef) - 3.321928) / 6.643856, 0.0, 1.0); // 10× to 1000× the typical mass
    grown = grown * grown * (3.0 - 2.0 * grown);
    worldR = debrisSize * 3.617e-3 * pow(mSun, 1.0 / 3.0) / lengthUnit; // (not Size ×: what collides)
    minPx = minPixels * mix(0.7, 1.4, grown);
    color = mix(vec3(0.62, 0.55, 0.48) * (0.6 * brightness), planetColor(mSun, uint(ii)) * 1.4, grown);
  } else if (kind == 2) { // planet
    float r = EARTH_RADIUS * planetRadius(mSun / EARTH_MASS);
    worldR = r * toWorld;
    minPx = minRadiusPx(r);
    color = planetColor(mSun, uint(ii)) * 1.4;
  } else if (kind == 3) { // star
    float r = SUN_RADIUS * starRadius(mSun);
    worldR = r * toWorld;
    minPx = minRadiusPx(r);
    extent = 3.0;
    color = starColor(mSun) * 1.6;
  } else if (kind == 4) { // black hole: accretion ring
    float r = 3.0 * SUN_RADIUS * pow(mSun, 1.0 / 3.0);
    worldR = r * toWorld;
    minPx = minRadiusPx(r);
    extent = HOLE_EXTENT;
    color = vec3(1.0, 0.55, 0.22) * 2.5;
  } else { // particle: speed color; heavy ones as a white glow
    float massRatio = max(m / massRef, 1e-6);
    float sizeF = clamp(pow(massRatio, 1.0 / 3.0), 1.0, 5.0);
    worldR = radius * sizeF;
    minPx = minPixels * sizeF;
    float t = clamp(length(v4.xyz) / speedScale, 0.0, 1.0);
    color = massRatio > 50.0 ? vec3(3.0, 2.6, 2.0) : palette(t) * brightness;
  }
  vec4 clip = viewProj * vec4(p.xyz, 1.0);
  vec2 r = max(worldR * projScale, (minPx * 2.0 / viewport) * clip.w);
  // on-screen size limits (particles.wgsl): debris and particles at most 24 px, the rest 1.5 screen heights
  float maxR = (kind <= 1 ? 48.0 / viewport.y : 3.0) * clip.w;
  r = min(r, vec2(maxR * viewport.y / viewport.x, maxR));
  gl_Position = vec4(clip.xy + corner * r * extent, clip.zw);
  if (v4.w < -0.5) gl_Position = vec4(0.0, 0.0, 2.0, 1.0); // merged into another body: not drawn
  uv = corner * extent;
}`;

const PARTICLES_FS = `#version 300 es
precision highp float;
in vec2 uv;
in vec3 color;
flat in int kind;
flat in float grown;
out vec4 outColor;
const float HOLE_EXTENT = 2.2;
void main() {
  float r2 = dot(uv, uv), r = sqrt(r2);
  vec3 c;
  if (kind == 2) {
    float edge = 1.0 - smoothstep(0.85, 1.0, r);
    float limb = 0.55 + 0.45 * sqrt(clamp(1.0 - r2, 0.0, 1.0));
    c = color * (edge * limb);
  } else if (kind == 1) {
    float a = clamp(1.0 - r2, 0.0, 1.0);
    float edge = 1.0 - smoothstep(0.85, 1.0, r);
    float limb = 0.55 + 0.45 * sqrt(clamp(1.0 - r2, 0.0, 1.0));
    c = color * mix(a * a * a, edge * limb, grown);
  } else if (kind == 3) {
    float core = 1.0 - smoothstep(0.8, 1.0, r);
    float glow = exp(-1.6 * r2) * clamp(1.0 - r / 3.0, 0.0, 1.0);
    c = color * (core + 0.35 * glow);
  } else if (kind == 4) {
    float ring = exp(-pow((r - 0.9) / 0.14, 2.0));
    float halo = 0.25 * exp(-pow((r - 1.0) / 0.35, 2.0)) * (1.0 - smoothstep(1.3, HOLE_EXTENT, r));
    c = color * (ring + halo) * step(0.55, r);
  } else {
    float a = clamp(1.0 - r2, 0.0, 1.0);
    c = color * (a * a * a);
  }
  outColor = vec4(c, 1.0);
}`;

const FADE_FS = `#version 300 es
precision highp float;
out vec4 o;
void main() { o = vec4(0.0); }`;

const TONEMAP_FS = `#version 300 es
precision highp float;
uniform sampler2D hdr;
uniform float exposure;
out vec4 o;
void main() {
  vec3 c = texelFetch(hdr, ivec2(gl_FragCoord.xy), 0).rgb * exposure;
  o = vec4(pow(1.0 - exp(-c), vec3(1.0 / 2.2)), 1.0);
}`;

export class WebGLRenderer {
  constructor(gl) {
    this.gl = gl;
    this.particles = program(gl, PARTICLES_VS, PARTICLES_FS);
    this.fade = program(gl, FULLSCREEN_VS, FADE_FS);
    this.tonemap = program(gl, FULLSCREEN_VS, TONEMAP_FS);
    this.vao = gl.createVertexArray();
    this.width = this.height = 0;
    this.clearNextFrame = true;
  }

  resize(w, h) {
    if (w === this.width && h === this.height) return;
    const gl = this.gl;
    this.width = w;
    this.height = h;
    if (this.hdr) {
      gl.deleteTexture(this.hdr);
      gl.deleteFramebuffer(this.fb);
    }
    this.hdr = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.hdr);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, w, h);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.hdr, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Half-float render targets are not supported on this device.');
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.clearNextFrame = true;
  }

  // opts as in src/renderer.js: radius, minPixels, brightness, speedScale, massRef, sizeScale, units, trails, trailFade
  render(sim, camera, opts) {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    gl.viewport(0, 0, this.width, this.height);
    const keep = opts.trails && !this.clearNextFrame;
    this.clearNextFrame = false;
    gl.enable(gl.BLEND);
    if (keep) {
      gl.useProgram(this.fade.p);
      gl.blendFunc(gl.ZERO, gl.CONSTANT_COLOR);
      const f = opts.trailFade;
      gl.blendColor(f, f, f, f);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    } else {
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    if (sim.count > 0) {
      const { p, u } = this.particles;
      gl.useProgram(p);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sim.state.pos);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, sim.state.vel);
      gl.uniform1i(u.posTex, 0);
      gl.uniform1i(u.velTex, 1);
      gl.uniformMatrix4fv(u.viewProj, false, camera.viewProj);
      gl.uniform2f(u.projScale, camera.projScale[0], camera.projScale[1]);
      gl.uniform2f(u.viewport, this.width, this.height);
      gl.uniform1f(u.radius, opts.radius);
      gl.uniform1f(u.minPixels, opts.minPixels);
      gl.uniform1f(u.brightness, opts.brightness);
      gl.uniform1f(u.speedScale, opts.speedScale);
      gl.uniform1f(u.massRef, opts.massRef);
      gl.uniform1f(u.sizeScale, opts.sizeScale ?? 1);
      gl.uniform1f(u.massUnit, opts.units?.mass ?? 1);
      gl.uniform1f(u.lengthUnit, opts.units?.lengthAU ?? 1);
      gl.uniform1f(u.debrisSize, opts.debrisSize ?? Settings.physics.debrisSize);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, sim.count);
    }
    gl.disable(gl.BLEND);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);
    const t = this.tonemap;
    gl.useProgram(t.p);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.hdr);
    gl.uniform1i(t.u.hdr, 0);
    gl.uniform1f(t.u.exposure, 1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }
}
