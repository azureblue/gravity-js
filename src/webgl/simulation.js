// All-pairs gravity in WebGL2 (no compute shaders): the GPGPU way. The state lives
// in float textures, W bodies per row: pos (x, y, z, mass) and vel (vx, vy, vz, type).
// A step is one full-screen draw into the other pair of textures (ping-pong), one
// fragment per body; each fragment loops over every body (texelFetch) and writes its
// body's new position and velocity (two render targets). Same physics as the WebGPU
// all-pairs page: Plummer softening, kick then drift, fixed step.

import { radiusOf } from '../bodysoftening.js';
import { Settings } from '../settings.js';

export const W = 256; // bodies per texture row
export const REAL_MAX = 64; // real bodies (planets, stars, black holes) with per-body softening

const VS = `#version 300 es
void main() {
  // fullscreen triangle
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

// UNROLL source bodies per iteration; rows are full (unused texels have mass 0).
const STEP_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D posTex;
uniform sampler2D velTex;
uniform int rows;      // rows holding bodies
uniform float eps2;
uniform float kick;    // G dt
uniform float dt;
// Pairs of real bodies are softened by the larger radius × bodySoft (src/bodysoftening.js);
// the real bodies are listed here (texel index, radius in simulation units).
uniform int realCount;
uniform int realIndex[${REAL_MAX}];
uniform float realRadius[${REAL_MAX}];
uniform float bodySoft;
uniform int collisions; // 1: real bodies that touch merge (src/shaders/body_softening.wgsl has the rules),
                        // and they swallow the particles and debris inside them (accretion)
uniform float debrisSize, debrisContact, massUnit, lengthAU;
layout(location = 0) out vec4 posOut;

vec4 realPos(int k) { int j = realIndex[k]; return texelFetch(posTex, ivec2(j % ${W}, j / ${W}), 0); }
vec4 realVel(int k) { int j = realIndex[k]; return texelFetch(velTex, ivec2(j % ${W}, j / ${W}), 0); }
bool heavierK(int a, int b) {
  float ma = realPos(a).w, mb = realPos(b).w;
  return ma > mb || (ma == mb && realIndex[a] < realIndex[b]);
}
// The list slot of the body that absorbs list slot t (the heaviest heavier real body it touches), -1 none.
int absorberOf(int t) {
  vec4 pt = realPos(t);
  if (pt.w <= 0.0) return -1;
  int best = -1;
  for (int j = 0; j < realCount; j++) {
    if (j == t || !heavierK(j, t)) continue;
    vec4 pj = realPos(j);
    if (pj.w <= 0.0) continue;
    vec3 d = pj.xyz - pt.xyz;
    float reach = realRadius[t] + realRadius[j];
    if (dot(d, d) >= reach * reach) continue;
    if (best < 0 || heavierK(j, best)) best = j;
  }
  return best;
}
// the contact radius of debris (physics.debrisContact × its collision size)
float debrisRadius(float m) { return debrisContact * debrisSize * 3.617e-3 * pow(max(m * massUnit, 0.0), 1.0 / 3.0) / lengthAU; }
// The list slot of the real body that swallows a particle or debris body (p, type), -1 none:
// the heaviest one it is inside (the real body's radius plus, for debris, its own).
int swallowerOf(vec4 p, float type) {
  float ri = type > 0.5 ? debrisRadius(p.w) : 0.0;
  int best = -1;
  for (int k = 0; k < realCount; k++) {
    vec4 q = realPos(k);
    if (q.w <= 0.0) continue;
    vec3 d = q.xyz - p.xyz;
    float reach = realRadius[k] + ri;
    if (dot(d, d) < reach * reach && (best < 0 || heavierK(k, best))) best = k;
  }
  return best;
}
layout(location = 1) out vec4 velOut;
void main() {
  ivec2 me = ivec2(gl_FragCoord.xy);
  vec4 p = texelFetch(posTex, me, 0);
  vec4 v = texelFetch(velTex, me, 0);
  vec3 acc = vec3(0.0);
  for (int y = 0; y < rows; y++) {
    for (int x = 0; x < ${W}; x += 4) {
      vec4 q0 = texelFetch(posTex, ivec2(x, y), 0);
      vec4 q1 = texelFetch(posTex, ivec2(x + 1, y), 0);
      vec4 q2 = texelFetch(posTex, ivec2(x + 2, y), 0);
      vec4 q3 = texelFetch(posTex, ivec2(x + 3, y), 0);
      vec3 d0 = q0.xyz - p.xyz, d1 = q1.xyz - p.xyz, d2 = q2.xyz - p.xyz, d3 = q3.xyz - p.xyz;
      float r0 = inversesqrt(dot(d0, d0) + eps2);
      float r1 = inversesqrt(dot(d1, d1) + eps2);
      float r2 = inversesqrt(dot(d2, d2) + eps2);
      float r3 = inversesqrt(dot(d3, d3) + eps2);
      acc += d0 * (q0.w * r0 * r0 * r0) + d1 * (q1.w * r1 * r1 * r1)
           + d2 * (q2.w * r2 * r2 * r2) + d3 * (q3.w * r3 * r3 * r3); // self: d = 0, no force
    }
  }
  if (v.w >= 1.5 && realCount > 1 && bodySoft > 0.0) {
    // a real body: correct its pairs with the other real bodies (their softening is the larger radius)
    int self = me.y * ${W} + me.x;
    float ri = 0.0;
    for (int k = 0; k < realCount; k++) if (realIndex[k] == self) ri = realRadius[k];
    for (int k = 0; k < realCount; k++) {
      int j = realIndex[k];
      if (j == self) continue;
      float e = bodySoft * max(ri, realRadius[k]);
      float e2 = e * e;
      if (e2 <= eps2) continue;
      vec4 q = texelFetch(posTex, ivec2(j % ${W}, j / ${W}), 0);
      vec3 d = q.xyz - p.xyz;
      float r2 = dot(d, d);
      float a = inversesqrt(r2 + e2), b = inversesqrt(r2 + eps2);
      acc += d * (q.w * (a * a * a - b * b * b));
    }
  }
  if (collisions == 1 && v.w > -0.5 && v.w < 1.5 && p.w > 0.0 && realCount > 0) {
    // a particle or debris body inside a real body is swallowed (unless that one is absorbed itself: next step)
    int s = swallowerOf(p, floor(v.w + 0.5));
    if (s >= 0 && absorberOf(s) < 0) {
      posOut = vec4(p.xyz, 0.0);
      velOut = vec4(0.0, 0.0, 0.0, -1.0);
      return;
    }
  }
  if (collisions == 1 && v.w >= 1.5 && realCount > 0) {
    // merging, from the state at the start of the step
    int self = me.y * ${W} + me.x, mine = -1;
    for (int k = 0; k < realCount; k++) if (realIndex[k] == self) mine = k;
    if (mine >= 0) {
      int a = absorberOf(mine);
      if (a >= 0) {
        if (absorberOf(a) < 0) { // absorbed (else: its absorber is being absorbed itself; next step)
          posOut = vec4(p.xyz, 0.0);
          velOut = vec4(0.0, 0.0, 0.0, -1.0);
          return;
        }
      } else {
        float m = p.w, heaviest = p.w;
        vec3 mx = p.xyz * m, mv = v.xyz * m;
        float kind = floor(v.w + 0.5);
        for (int k = 0; k < realCount; k++) {
          if (k == mine || absorberOf(k) != mine) continue;
          vec4 q = realPos(k), qv = realVel(k);
          // its pull (summed above, with the pair's softening) is now internal: take it out
          vec3 d = q.xyz - p.xyz;
          float e = bodySoft * max(realRadius[mine], realRadius[k]);
          float b = inversesqrt(dot(d, d) + max(eps2, e * e));
          acc -= d * (q.w * b * b * b);
          m += q.w;
          mx += q.xyz * q.w;
          mv += qv.xyz * q.w;
          float ko = floor(qv.w + 0.5);
          if (ko > kind && q.w * 2.0 >= heaviest) kind = ko;
        }
        // the particles and debris it swallows: every body, checked (at most REAL_MAX fragments do this)
        int rows = textureSize(posTex, 0).y;
        for (int y = 0; y < rows; y++) {
          for (int x = 0; x < ${W}; x++) {
            vec4 qv = texelFetch(velTex, ivec2(x, y), 0);
            if (qv.w <= -0.5 || qv.w >= 1.5) continue;
            vec4 q = texelFetch(posTex, ivec2(x, y), 0);
            if (q.w <= 0.0) continue;
            vec3 d = q.xyz - p.xyz;
            float reach = realRadius[mine] + (qv.w > 0.5 ? debrisRadius(q.w) : 0.0);
            if (dot(d, d) >= reach * reach || swallowerOf(q, floor(qv.w + 0.5)) != mine) continue;
            float b = inversesqrt(dot(d, d) + eps2); // its pull (summed above) is now internal
            acc -= d * (q.w * b * b * b);
            m += q.w;
            mx += q.xyz * q.w;
            mv += qv.xyz * q.w;
          }
        }
        p = vec4(mx / m, m);
        v = vec4(mv / m, kind);
      }
    }
  }
  v.xyz += acc * kick;
  velOut = v;
  posOut = vec4(p.xyz + v.xyz * dt, p.w);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`Shader: ${gl.getShaderInfoLog(s)}`);
  return s;
}

export function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`Program: ${gl.getProgramInfoLog(p)}`);
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const name = gl.getActiveUniform(p, i).name;
    u[name] = gl.getUniformLocation(p, name);
  }
  return { p, u };
}

export const FULLSCREEN_VS = VS;

export class WebGLSimulation {
  constructor(gl) {
    this.gl = gl;
    this.stepProgram = program(gl, VS, STEP_FS);
    this.vao = gl.createVertexArray(); // no attributes: positions come from gl_VertexID
    this.count = 0;
    this.rowsCap = 0;
    this.current = 0;
    this.time = 0;
    this.version = 0;
  }

  // Rows for n bodies, and a capacity with headroom (doubling).
  static rowsFor(n) {
    return Math.max(1, Math.ceil(n / W));
  }

  // Two state pairs (pos, vel) of `rows` rows, each pair a framebuffer with two targets.
  allocate(rows) {
    const gl = this.gl;
    this.destroy();
    this.rowsCap = rows;
    this.states = [0, 1].map(() => {
      const tex = [0, 1].map(() => {
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, W, rows);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        // zero-filled (texStorage leaves it undefined): unused texels must have mass 0
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, rows, gl.RGBA, gl.FLOAT, new Float32Array(4 * W * rows));
        return t;
      });
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex[0], 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, tex[1], 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Float render targets are not supported on this device.');
      return { pos: tex[0], vel: tex[1], fb };
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.current = 0;
    this.version++;
  }

  // Writes bodies [first, first + k) of the current state from pos/vel (4 floats each).
  write(first, pos, vel) {
    const gl = this.gl;
    const s = this.states[this.current];
    const k = pos.length / 4;
    for (let i = 0; i < k; ) {
      const idx = first + i, x = idx % W, y = Math.floor(idx / W);
      const len = Math.min(W - x, k - i);
      for (const [t, data] of [[s.pos, pos], [s.vel, vel]]) {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, len, 1, gl.RGBA, gl.FLOAT, data.subarray(4 * i, 4 * (i + len)));
      }
      i += len;
    }
  }

  // units: the scenario's (the radii of real bodies come from their masses in solar masses).
  load(pos, vel, units) {
    this.units = units;
    this.real = [];
    this.noteReal(0, pos, vel);
    const n = pos.length / 4;
    this.allocate(Math.max(WebGLSimulation.rowsFor(n), 4));
    this.count = n;
    this.write(0, pos, vel);
    this.time = 0;
  }

  // Adds bodies at the end; grows the textures (doubling) and copies the state over.
  append(pos, vel) {
    const gl = this.gl;
    const k = pos.length / 4;
    const need = WebGLSimulation.rowsFor(this.count + k);
    if (need > this.rowsCap) {
      const old = this.states[this.current];
      const oldRows = WebGLSimulation.rowsFor(this.count);
      const keep = this.states;
      this.states = null; // allocate() would delete them
      this.allocate(Math.max(need, 2 * this.rowsCap));
      const s = this.states[0];
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, old.fb);
      for (const [att, tex] of [[gl.COLOR_ATTACHMENT0, s.pos], [gl.COLOR_ATTACHMENT1, s.vel]]) {
        gl.readBuffer(att);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, W, oldRows);
      }
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      for (const st of keep) {
        gl.deleteTexture(st.pos);
        gl.deleteTexture(st.vel);
        gl.deleteFramebuffer(st.fb);
      }
    }
    this.noteReal(this.count, pos, vel);
    this.write(this.count, pos, vel);
    this.count += k;
  }

  // Lists the real bodies among bodies [first, ...) for the per-body softening (at most REAL_MAX).
  noteReal(first, pos, vel) {
    for (let i = 0; i < pos.length / 4 && this.real.length < REAL_MAX; i++) {
      const r = radiusOf(pos, vel, i, this.units);
      if (r > 0) this.real.push([first + i, r]);
    }
  }

  get rows() {
    return WebGLSimulation.rowsFor(this.count);
  }

  get state() {
    return this.states[this.current];
  }

  step({ dt, G, softening, substeps, bodySoftening = 0, collisions = false, debrisSize = 100, debrisContact = 0.5 }) {
    const gl = this.gl;
    if (this.count === 0) {
      this.time += dt * substeps;
      return;
    }
    const { p, u } = this.stepProgram;
    gl.useProgram(p);
    gl.bindVertexArray(this.vao);
    gl.disable(gl.BLEND);
    gl.uniform1i(u.posTex, 0);
    gl.uniform1i(u.velTex, 1);
    gl.uniform1i(u.rows, this.rows);
    gl.uniform1f(u.eps2, Math.max(softening * softening, 1e-12));
    gl.uniform1f(u.kick, G * dt);
    gl.uniform1f(u.dt, dt);
    gl.uniform1f(u.bodySoft, bodySoftening);
    gl.uniform1i(u.collisions, collisions ? 1 : 0);
    gl.uniform1f(u.debrisSize, debrisSize);
    gl.uniform1f(u.debrisContact, debrisContact);
    gl.uniform1f(u.massUnit, this.units?.mass ?? 1);
    gl.uniform1f(u.lengthAU, this.units?.lengthAU ?? 1);
    gl.uniform1i(u.realCount, this.real.length);
    if (this.real.length) {
      gl.uniform1iv(u['realIndex[0]'], this.real.map((r) => r[0]));
      gl.uniform1fv(u['realRadius[0]'], this.real.map((r) => r[1]));
    }
    gl.viewport(0, 0, W, this.rows);
    for (let s = 0; s < substeps; s++) {
      const src = this.states[this.current], dst = this.states[1 - this.current];
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, src.pos);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, src.vel);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.current = 1 - this.current;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.time += dt * substeps;
  }

  destroy() {
    const gl = this.gl;
    for (const st of this.states ?? []) {
      gl.deleteTexture(st.pos);
      gl.deleteTexture(st.vel);
      gl.deleteFramebuffer(st.fb);
    }
    this.states = null;
  }
}
