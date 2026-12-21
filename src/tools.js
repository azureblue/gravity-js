// Interactive tools shared by every page: navigation (pan/zoom) and adding
// bodies while the simulation runs.
//
//   Navigate  left-drag pans (right/middle-drag pans in every tool, wheel zooms)
//   Body      press to place, drag to set the velocity vector, release to add
//   Brush     paint many light bodies while dragging (still, thrown along the
//             stroke, or swirling around the brush)
//   Galaxy    stamp a small galaxy (black-hole core + disk); drag sets its velocity
//
// Body and Brush have a type (star, planet, black hole, debris, particle): it
// only changes how bodies are drawn (size and color follow type and mass).
//
// The page supplies onAdd(pos, vel): Float32Arrays of (x, y, z, m) and
// (vx, vy, vz, w), 4 floats per new body. An overlay canvas shows previews.
import { makeGalaxy, TYPE } from './presets.js';
import { Settings } from './settings.js';
import { UNITS, formatLength, formatMass, formatMassSun, formatSpeed, roundLength } from './units.js';

// Body types (drawing only; stored in vel.w).
const TYPES = [
  [String(TYPE.star), 'Star'],
  [String(TYPE.planet), 'Planet'],
  [String(TYPE.hole), 'Black hole'],
  [String(TYPE.debris), 'Debris'],
  [String(TYPE.particle), 'Particle'],
];

const TOOLS = [
  { id: 'navigate', name: 'Navigate', key: '1' },
  { id: 'body', name: 'Body', key: '2' },
  { id: 'brush', name: 'Brush', key: '3' },
  { id: 'galaxy', name: 'Galaxy', key: '4' },
];

// Body and brush masses are real masses in solar masses, converted to the
// scenario's units (src/units.js) when bodies are added: a Sun weighs a Sun in
// a planetary system and in a galaxy alike. Quick references under those sliders:
const MASS_REFS = [
  { sym: '☾', name: 'Moon', m: 3.6943e-8 },
  { sym: '⊕', name: 'Earth', m: 3.0035e-6 },
  { sym: '♃', name: 'Jupiter', m: 9.5479e-4 },
  { sym: '☉', name: 'Sun', m: 1 },
  { sym: '●', name: 'Sagittarius A*, the Milky Way\'s black hole', m: 4.3e6 },
];

// "Like ..." presets of the Body tool: type and mass together.
const BODY_PRESETS = [
  { name: 'Moon', type: TYPE.planet, m: 3.6943e-8 },
  { name: 'Mercury', type: TYPE.planet, m: 1.6601e-7 },
  { name: 'Mars', type: TYPE.planet, m: 3.2272e-7 },
  { name: 'Earth', type: TYPE.planet, m: 3.0035e-6 },
  { name: 'Neptune', type: TYPE.planet, m: 5.1514e-5 },
  { name: 'Saturn', type: TYPE.planet, m: 2.8589e-4 },
  { name: 'Jupiter', type: TYPE.planet, m: 9.5479e-4 },
  { name: 'Brown dwarf (40 Jupiters)', type: TYPE.star, m: 0.038 },
  { name: 'Red dwarf (0.2 Suns)', type: TYPE.star, m: 0.2 },
  { name: 'Sun', type: TYPE.star, m: 1 },
  { name: 'Blue star (10 Suns)', type: TYPE.star, m: 10 },
  { name: 'Stellar black hole (10 Suns)', type: TYPE.hole, m: 10 },
  { name: 'Massive black hole (1000 Suns)', type: TYPE.hole, m: 1000 },
  { name: 'Sagittarius A* (4.3 million Suns)', type: TYPE.hole, m: 4.3e6 },
  { name: 'Quasar black hole (1 billion Suns)', type: TYPE.hole, m: 1e9 },
];

// Parameters per tool. log: the slider moves the exponent (value = 10^slider).
// mass: show the mass references and a "≈ ..." readout under the slider.
// The starting values are Settings.tools (settings.js); value here is only the
// slider/option form of a value that has no setting.
const PARAMS = {
  body: [
    { id: 'like', label: 'Like', options: [['', 'Custom'], ...BODY_PRESETS.map((b, i) => [String(i), b.name])], value: '', title: 'Sets type and mass together' },
    { id: 'type', label: 'Type', options: TYPES, value: String(TYPE.star), title: 'How it is drawn: size and color follow the type and mass' },
    { id: 'mass', label: 'Mass', log: true, mass: true, min: -9, max: 10, step: 0.05, value: -1, title: 'Solar masses: Moon 3.7e−8, Earth 3e−6, Jupiter 9.5e−4, Sun 1, the Milky Way\'s black hole 4.3e6' },
    { id: 'velScale', label: 'Velocity ×', min: 0, max: 4, step: 0.05, value: 1, title: 'Speed per world unit of drag' },
  ],
  brush: [
    { id: 'type', label: 'Type', options: TYPES, value: String(TYPE.particle) },
    { id: 'radius', label: 'Radius', log: true, length: true, min: -2.5, max: 0, step: 0.05, value: -1 },
    { id: 'rate', label: 'Bodies/s', log: true, min: 0.5, max: 4.3, step: 0.05, value: 2.7 },
    { id: 'mass', label: 'Mass each', log: true, mass: true, min: -9, max: 8, step: 0.05, value: -5, title: 'Solar masses' },
    { id: 'mode', label: 'Velocity', options: [['still', 'Still'], ['stroke', 'Along stroke'], ['swirl', 'Swirl']], value: 'stroke' },
    { id: 'amount', label: 'Amount', min: 0, max: 4, step: 0.05, value: 1, title: 'Stroke: × mouse speed. Swirl: tangential speed at the brush edge.' },
    { id: 'jitter', label: 'Jitter', min: 0, max: 0.5, step: 0.01, value: 0.02, title: 'Random velocity added to every body' },
  ],
  galaxy: [
    { id: 'count', label: 'Bodies', log: true, min: 2, max: 4.5, step: 0.05, value: 3.3, int: true },
    // in the scenario's units (a galaxy's size follows the scenario's scale), shown in real ones
    { id: 'radius', label: 'Radius', log: true, length: true, min: -1.5, max: 0.5, step: 0.05, value: -0.4 },
    { id: 'coreMass', label: 'Core mass', log: true, simMass: true, min: -3, max: 1, step: 0.05, value: -0.4 },
    { id: 'diskMass', label: 'Disk mass', log: true, simMass: true, min: -4, max: 0.5, step: 0.05, value: -1 },
    { id: 'spin', label: 'Spin', options: [['1', 'Counter-clockwise'], ['-1', 'Clockwise']], value: '1' },
    { id: 'velScale', label: 'Velocity ×', min: 0, max: 4, step: 0.05, value: 1 },
  ],
};

const CSS = `
#tools { position: fixed; top: 10px; right: 10px; width: 256px; padding: 10px 12px;
  background: rgba(18, 20, 28, 0.82); border: 1px solid rgba(255,255,255,0.08);
  border-radius: 8px; backdrop-filter: blur(6px); user-select: none; color: #ddd;
  font: 12px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
#tools.hidden { display: none; }
#tools .toolbar { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-bottom: 6px; }
#tools .toolbar button { background: #262a36; color: #eee; border: 1px solid #3a3f4e; border-radius: 4px;
  padding: 4px 0; font: inherit; cursor: pointer; }
#tools .toolbar button.on { background: #3d5a99; border-color: #6d8fd6; }
#tools .trow { display: grid; grid-template-columns: 70px 1fr 80px; align-items: center; gap: 6px; margin: 5px 0; }
#tools .trow.two { grid-template-columns: 74px 1fr; }
#tools .trow output { text-align: right; font-variant-numeric: tabular-nums; color: #aab; }
#tools input[type=range] { width: 100%; accent-color: #8ab4ff; }
#tools select { background: #262a36; color: #eee; border: 1px solid #3a3f4e; border-radius: 4px; padding: 2px 4px; font: inherit; min-width: 0; width: 100%; }
#tools .hint { color: #778; margin-top: 6px; }
#tools .note { color: #e8b86a; margin-top: 6px; }
#tools .note:empty { display: none; }
#tools .massinfo { display: flex; align-items: center; gap: 4px; margin: -2px 0 6px 0; color: #9ab; }
#tools .massinfo button { background: #262a36; color: #ddd; border: 1px solid #3a3f4e; border-radius: 4px;
  padding: 0 5px; font: 13px/18px system-ui, sans-serif; cursor: pointer; }
#tools .massinfo button:hover { background: #31364a; }
#tools .massinfo span { margin-left: auto; white-space: nowrap; font-variant-numeric: tabular-nums; }
#overlay { position: fixed; inset: 0; width: 100vw; height: 100vh; pointer-events: none; }
`;

const HINTS = {
  navigate: 'Drag: pan · Wheel: zoom',
  body: 'Press to place, drag to aim, release to add. Right-drag: pan',
  brush: 'Drag to paint bodies. Right-drag: pan',
  galaxy: 'Press to place, drag to aim, release to add. Right-drag: pan',
};

function fmt(v) {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1000) return v.toFixed(0);
  if (a >= 1) return v.toPrecision(3).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
  return v.toExponential(1).replace('e-', 'e−');
}

// A parameter's starting value from Settings.tools, in the form the panel keeps
// (option values are strings, log sliders hold the exponent).
function startValue(tool, p) {
  const v = Settings.tools[tool]?.[p.id];
  if (v === undefined) return p.value;
  let value;
  if (p.id === 'type') value = TYPE[v] === undefined ? undefined : String(TYPE[v]);
  else if (p.id === 'like') {
    const i = BODY_PRESETS.findIndex((b) => b.name.toLowerCase().startsWith(v.toLowerCase()));
    value = v === '' ? '' : i < 0 ? undefined : String(i);
  }
  else if (p.options) value = p.options.some(([o]) => o === String(v)) ? String(v) : undefined;
  else value = p.log ? (v > 0 ? Math.log10(v) : undefined) : v;
  if (value === undefined) {
    console.warn(`Settings: ${JSON.stringify(v)} doesn't fit tools.${tool}.${p.id}`);
    return p.value;
  }
  return value;
}

export class Toolset {
  // canvas: the WebGPU canvas; camera: Camera2D;
  // onAdd(pos, vel): add bodies; onViewChange(): the camera moved (e.g. clear trails);
  // softening(): current softening (galaxy disks are set up with it).
  // units(): the scenario's units (src/units.js) for converting and showing values.
  // note(tool, mass): a warning to show under the tool's rows, or '' (mass: of the bodies the tool adds, in
  // simulation units; the galaxy tool: its disk particles).
  constructor({ canvas, camera, onAdd, onViewChange = () => {}, softening = () => 0.02, units = () => UNITS.solar, note = () => '' }) {
    this.units = units;
    this.note = note;
    this.canvas = canvas;
    this.camera = camera;
    this.onAdd = onAdd;
    this.onViewChange = onViewChange;
    this.softening = softening;
    this.tool = 'navigate';
    this.values = {};
    for (const [tool, params] of Object.entries(PARAMS)) {
      this.values[tool] = Object.fromEntries(params.map((p) => [p.id, startValue(tool, p)]));
    }
    const like = this.values.body.like; // a body preset sets type and mass
    if (like !== '') {
      this.values.body.type = String(BODY_PRESETS[+like].type);
      this.values.body.mass = Math.log10(BODY_PRESETS[+like].m);
    }
    this.pointer = null; // { x, y } CSS px of the last pointer position
    this.action = null; // current drag: { kind, ... }
    this.brushCarry = 0;
    this.strokeVel = [0, 0];

    const style = document.createElement('style');
    style.textContent = CSS;
    document.head.appendChild(style);
    this.overlay = document.createElement('canvas');
    this.overlay.id = 'overlay';
    document.body.appendChild(this.overlay);
    this.ctx = this.overlay.getContext('2d');
    this.buildPanel();
    this.bindInput();
    this.lastTime = performance.now();
    requestAnimationFrame((t) => this.tick(t));
  }

  // ---------- panel ----------
  buildPanel() {
    const panel = (this.panel = document.createElement('div'));
    panel.id = 'tools';
    const bar = document.createElement('div');
    bar.className = 'toolbar';
    this.buttons = {};
    for (const t of TOOLS) {
      const b = document.createElement('button');
      b.textContent = t.name;
      b.title = `${t.name} (${t.key})`;
      b.addEventListener('click', () => this.select(t.id));
      bar.appendChild(b);
      this.buttons[t.id] = b;
    }
    panel.appendChild(bar);
    this.paramBox = document.createElement('div');
    panel.appendChild(this.paramBox);
    this.noteBox = document.createElement('div');
    this.noteBox.className = 'note';
    panel.appendChild(this.noteBox);
    this.hint = document.createElement('div');
    this.hint.className = 'hint';
    panel.appendChild(this.hint);
    document.body.appendChild(panel);
    const tool = Settings.tools.tool;
    if (!TOOLS.some((t) => t.id === tool)) console.warn(`Settings: no tool "${tool}"`);
    this.select(TOOLS.some((t) => t.id === tool) ? tool : 'navigate');
  }

  select(tool) {
    this.tool = tool;
    this.action = null;
    for (const [id, b] of Object.entries(this.buttons)) b.classList.toggle('on', id === tool);
    this.canvas.style.cursor = tool === 'navigate' ? 'grab' : 'crosshair';
    this.hint.textContent = HINTS[tool];
    this.paramBox.replaceChildren();
    for (const p of PARAMS[tool] ?? []) this.paramBox.appendChild(this.paramRow(tool, p));
  }

  paramRow(tool, p) {
    const row = document.createElement('div');
    const label = document.createElement('label');
    label.textContent = p.label;
    if (p.title) label.title = p.title;
    if (p.options) {
      row.className = 'trow two';
      const sel = document.createElement('select');
      for (const [v, text] of p.options) sel.add(new Option(text, v, false, v === this.values[tool][p.id]));
      sel.addEventListener('change', () => {
        this.values[tool][p.id] = sel.value;
        if (p.id === 'like' && sel.value !== '') {
          const b = BODY_PRESETS[Number(sel.value)];
          this.values[tool].type = String(b.type);
          this.values[tool].mass = Math.log10(b.m);
          this.select(tool); // redraw the rows with the new values
        } else if (p.id === 'type' && 'like' in this.values[tool]) {
          this.unlike(tool);
        }
      });
      row.append(label, sel);
      return row;
    }
    row.className = 'trow';
    const input = Object.assign(document.createElement('input'), { type: 'range', min: p.min, max: p.max, step: p.step });
    input.value = this.values[tool][p.id];
    const out = document.createElement('output');
    let approx = null;
    const show = () => {
      const v = this.param(tool, p.id);
      out.textContent = p.length ? formatLength(v, this.units()) : p.simMass ? formatMass(v, this.units()) : fmt(v);
      if (approx) approx.textContent = `≈ ${formatMassSun(v)}`;
    };
    input.addEventListener('input', () => {
      this.values[tool][p.id] = parseFloat(input.value);
      if (p.mass) this.unlike(tool);
      show();
    });
    row.append(label, input, out);
    if (!p.mass) {
      show();
      return row;
    }
    // Mass cheat sheet: quick buttons for familiar masses + the current mass in familiar units.
    const info = document.createElement('div');
    info.className = 'massinfo';
    for (const ref of MASS_REFS) {
      const b = document.createElement('button');
      b.textContent = ref.sym;
      b.title = `${ref.name}: ${fmt(ref.m)} solar masses`;
      b.addEventListener('click', () => {
        this.values[tool][p.id] = Math.min(Math.max(Math.log10(ref.m), p.min), p.max);
        input.value = this.values[tool][p.id];
        this.unlike(tool);
        show();
      });
      info.appendChild(b);
    }
    approx = document.createElement('span');
    info.appendChild(approx);
    show();
    const box = document.createElement('div');
    box.append(row, info);
    return box;
  }

  // A manual change of type or mass means the body is no longer "like" a preset.
  unlike(tool) {
    if (!('like' in this.values[tool]) || this.values[tool].like === '') return;
    this.values[tool].like = '';
    const sel = this.paramBox.querySelector('select');
    if (sel) sel.value = '';
  }

  // Parameter value with log scale applied.
  param(tool, id) {
    const p = PARAMS[tool].find((q) => q.id === id);
    const v = this.values[tool][id];
    if (p.options) return v;
    const value = p.log ? 10 ** v : v;
    return p.int ? Math.round(value) : value;
  }

  toggleHidden() {
    this.panel.classList.toggle('hidden');
  }

  // ---------- input ----------
  world(e) {
    const r = this.canvas.getBoundingClientRect();
    return this.camera.screenToWorld(e.clientX - r.left, e.clientY - r.top, r.width, r.height);
  }

  bindInput() {
    const c = this.canvas;
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    // Pointers down on the canvas (touch: two of them pinch to zoom and pan).
    this.down = new Map();
    c.addEventListener('pointerdown', (e) => {
      try {
        c.setPointerCapture(e.pointerId);
      } catch {
        // some synthetic/pen pointers can't be captured; dragging still works inside the canvas
      }
      this.down.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.down.size >= 2) {
        // a second finger: pinch (whatever the first one started is dropped)
        this.action = { kind: 'pinch', ...this.pinchState() };
        this.pointer = null;
        return;
      }
      this.pointer = { x: e.clientX, y: e.clientY };
      const [wx, wy] = this.world(e);
      if (e.button !== 0 || this.tool === 'navigate') {
        this.action = { kind: 'pan', x: e.clientX, y: e.clientY };
        c.classList.add('dragging');
      } else if (this.tool === 'brush') {
        this.action = { kind: 'brush', last: [wx, wy], lastTime: performance.now() };
        this.strokeVel = [0, 0];
        this.brushCarry = 0;
      } else {
        this.action = { kind: this.tool, start: [wx, wy], end: [wx, wy] };
      }
    });
    // The pointer as seen over the whole window: over the simulation it shows the
    // tool's outline, over a panel none (and it returns as soon as the pointer
    // is back, whichever element reports the move first).
    window.addEventListener('pointermove', (e) => {
      this.pointer = e.target === c || this.action ? { x: e.clientX, y: e.clientY } : null;
    });
    c.addEventListener('pointermove', (e) => {
      if (this.down.has(e.pointerId)) this.down.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const a = this.action;
      if (a?.kind === 'pinch') {
        if (this.down.size < 2) return;
        const now = this.pinchState();
        const r = c.getBoundingClientRect();
        if (a.d > 0 && now.d > 0) this.camera.zoomAt(a.mx - r.left, a.my - r.top, r.width, r.height, a.d / now.d);
        this.camera.pan(now.mx - a.mx, now.my - a.my, c.clientWidth, c.clientHeight);
        Object.assign(a, now);
        this.onViewChange();
        return;
      }
      this.pointer = { x: e.clientX, y: e.clientY };
      if (!a) return;
      if (a.kind === 'pan') {
        this.camera.pan(e.clientX - a.x, e.clientY - a.y, c.clientWidth, c.clientHeight);
        a.x = e.clientX;
        a.y = e.clientY;
        this.onViewChange();
      } else if (a.kind === 'body' || a.kind === 'galaxy') {
        a.end = this.world(e);
      }
    });
    const end = (e) => {
      this.down.delete(e.pointerId);
      const a = this.action;
      if (a?.kind === 'pinch') {
        // the pinch ends when a finger lifts; the other one does nothing until it lifts too
        if (this.down.size < 2) this.action = this.down.size ? { kind: 'none' } : null;
        return;
      }
      this.action = null;
      c.classList.remove('dragging');
      if (!a || e.type === 'pointercancel') return;
      if (a.kind === 'body') this.addBody(a.start, a.end);
      if (a.kind === 'galaxy') this.addGalaxy(a.start, a.end);
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointerleave', () => !this.action && (this.pointer = null));
    document.addEventListener('pointerleave', () => !this.action && (this.pointer = null)); // left the window
    c.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const r = c.getBoundingClientRect();
        const scale = e.deltaMode === 1 ? 33 : 1; // lines -> pixels
        this.camera.zoomAt(e.clientX - r.left, e.clientY - r.top, r.width, r.height, Math.exp(e.deltaY * scale * 0.0015));
        this.onViewChange();
      },
      { passive: false },
    );
    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' || e.ctrlKey || e.metaKey || e.altKey) return;
      const t = TOOLS.find((x) => x.key === e.key);
      if (t) this.select(t.id);
      if (e.key === 'Escape') this.select('navigate');
    });
  }

  // Two touches: their distance and midpoint (CSS px).
  pinchState() {
    const [p, q] = [...this.down.values()];
    return { d: Math.hypot(p.x - q.x, p.y - q.y), mx: (p.x + q.x) / 2, my: (p.y + q.y) / 2 };
  }

  // ---------- adding bodies ----------
  addBody(start, end) {
    const k = this.param('body', 'velScale');
    const pos = new Float32Array([start[0], start[1], 0, this.param('body', 'mass') / this.units().mass]);
    const vel = new Float32Array([(end[0] - start[0]) * k, (end[1] - start[1]) * k, 0, Number(this.param('body', 'type'))]);
    this.onAdd(pos, vel);
  }

  addGalaxy(start, end) {
    const k = this.param('galaxy', 'velScale');
    const { pos, vel } = makeGalaxy({
      count: this.param('galaxy', 'count'),
      x: start[0],
      y: start[1],
      vx: (end[0] - start[0]) * k,
      vy: (end[1] - start[1]) * k,
      R: this.param('galaxy', 'radius'),
      Mcore: this.param('galaxy', 'coreMass'),
      Mdisk: this.param('galaxy', 'diskMass'),
      spin: Number(this.param('galaxy', 'spin')),
      eps: this.softening(),
    });
    this.onAdd(pos, vel);
  }

  // Emits rate * dt bodies inside the brush circle.
  paint(dt) {
    const a = this.action;
    const [cx, cy] = this.world({ clientX: this.pointer.x, clientY: this.pointer.y });
    // Mouse velocity in world units per second, smoothed.
    const now = performance.now();
    const span = Math.max((now - a.lastTime) / 1000, 1e-3);
    const mv = [(cx - a.last[0]) / span, (cy - a.last[1]) / span];
    this.strokeVel = this.strokeVel.map((v, i) => v + 0.3 * (mv[i] - v));
    a.last = [cx, cy];
    a.lastTime = now;

    this.brushCarry += this.param('brush', 'rate') * dt;
    const count = Math.floor(this.brushCarry);
    if (count <= 0) return;
    this.brushCarry -= count;
    const R = this.param('brush', 'radius');
    const m = this.param('brush', 'mass') / this.units().mass;
    const mode = this.param('brush', 'mode');
    const amount = this.param('brush', 'amount');
    const jitter = this.param('brush', 'jitter');
    const type = Number(this.param('brush', 'type'));
    const pos = new Float32Array(4 * count);
    const vel = new Float32Array(4 * count);
    for (let i = 0; i < count; i++) {
      const r = R * Math.sqrt(Math.random());
      const t = Math.random() * 2 * Math.PI;
      const dx = r * Math.cos(t), dy = r * Math.sin(t);
      let vx = 0, vy = 0;
      if (mode === 'stroke') {
        vx = this.strokeVel[0] * amount;
        vy = this.strokeVel[1] * amount;
      } else if (mode === 'swirl') {
        // Solid-body rotation: `amount` at the edge of the brush.
        vx = (-dy / R) * amount;
        vy = (dx / R) * amount;
      }
      const g = () => jitter * Math.sqrt(-2 * Math.log(Math.max(Math.random(), 1e-12))) * Math.cos(2 * Math.PI * Math.random());
      pos.set([cx + dx, cy + dy, 0, m], 4 * i);
      vel.set([vx + g(), vy + g(), 0, type], 4 * i);
    }
    this.onAdd(pos, vel);
  }

  // Mass (simulation units) of the bodies the current tool adds; the galaxy tool: a disk particle's.
  addedMass() {
    if (this.tool === 'body') return this.param('body', 'mass') / this.units().mass;
    if (this.tool === 'brush') return this.param('brush', 'mass') / this.units().mass;
    if (this.tool === 'galaxy') return this.param('galaxy', 'diskMass') / Math.max(this.param('galaxy', 'count'), 1);
    return 0;
  }

  // ---------- per frame: brush emission and overlay ----------
  // The next frame is requested first, and painting and drawing can't stop the
  // loop: an exception in either (say, from the page's onAdd) used to end it
  // for good, leaving the overlay blank while adding on release still worked.
  tick(now) {
    requestAnimationFrame((t) => this.tick(t));
    const dt = Math.min((now - this.lastTime) / 1000, 0.1);
    this.lastTime = now;
    try {
      if (this.action?.kind === 'brush' && this.pointer) this.paint(dt);
    } catch (e) {
      console.error('brush:', e);
    }
    try {
      const text = this.note(this.tool, this.addedMass()) || '';
      if (text !== this.noteBox.textContent) this.noteBox.textContent = text;
    } catch (e) {
      console.error('note:', e);
    }
    // The scenario (and with it the units the rows are shown in) may have changed.
    if (this.units() !== this.shownUnits) {
      this.shownUnits = this.units();
      if (!this.action) this.select(this.tool);
    }
    try {
      this.draw();
    } catch (e) {
      console.error('tool overlay:', e);
    }
  }

  // A scale bar of a round real length, bottom right.
  drawScale(r) {
    const ctx = this.ctx;
    const perPx = this.camera.worldPerPixel(r.height);
    if (!(perPx > 0)) return;
    const { length, label } = roundLength(140 * perPx, this.units());
    const px = length / perPx;
    const x1 = r.width - 24, x0 = x1 - px, y = r.height - 22;
    ctx.strokeStyle = 'rgba(200, 210, 230, 0.75)';
    ctx.fillStyle = 'rgba(200, 210, 230, 0.85)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x0, y - 5);
    ctx.lineTo(x0, y);
    ctx.lineTo(x1, y);
    ctx.lineTo(x1, y - 5);
    ctx.stroke();
    ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(label, (x0 + x1) / 2, y - 7);
    ctx.textAlign = 'start';
  }

  draw() {
    const o = this.overlay, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const w = o.clientWidth, h = o.clientHeight;
    if (o.width !== Math.round(w * dpr) || o.height !== Math.round(h * dpr)) {
      o.width = Math.round(w * dpr);
      o.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const r = this.canvas.getBoundingClientRect();
    if (!this.panel.classList.contains('hidden')) this.drawScale(r);
    if (this.tool === 'navigate') return;
    const toScreen = (p) => this.camera.worldToScreen(p[0], p[1], r.width, r.height);
    const pxPerWorld = 1 / this.camera.worldPerPixel(r.height);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = 'rgba(138, 180, 255, 0.9)';
    ctx.fillStyle = 'rgba(138, 180, 255, 0.9)';
    ctx.font = '12px system-ui, sans-serif';

    const a = this.action;
    if (this.tool === 'brush') {
      if (!this.pointer) return;
      ctx.beginPath();
      ctx.arc(this.pointer.x - r.left, this.pointer.y - r.top, this.param('brush', 'radius') * pxPerWorld, 0, 2 * Math.PI);
      ctx.stroke();
      return;
    }
    const center = a?.start ? toScreen(a.start) : this.pointer && [this.pointer.x - r.left, this.pointer.y - r.top];
    if (!center) return;
    const radius = this.tool === 'galaxy'
      ? this.param('galaxy', 'radius') * pxPerWorld
      : 3 + 2 * Math.cbrt(this.param('body', 'mass') / 1e-4); // a hint of size, not to scale
    ctx.beginPath();
    ctx.arc(center[0], center[1], Math.min(radius, 2000), 0, 2 * Math.PI);
    ctx.stroke();
    if (a?.start && (a.kind === 'body' || a.kind === 'galaxy')) {
      const tip = toScreen(a.end);
      const dx = tip[0] - center[0], dy = tip[1] - center[1];
      const len = Math.hypot(dx, dy);
      if (len > 2) {
        ctx.beginPath();
        ctx.moveTo(center[0], center[1]);
        ctx.lineTo(tip[0], tip[1]);
        const ux = dx / len, uy = dy / len;
        ctx.moveTo(tip[0], tip[1]);
        ctx.lineTo(tip[0] - 10 * ux + 5 * uy, tip[1] - 10 * uy - 5 * ux);
        ctx.moveTo(tip[0], tip[1]);
        ctx.lineTo(tip[0] - 10 * ux - 5 * uy, tip[1] - 10 * uy + 5 * ux);
        ctx.stroke();
        const k = this.param(a.kind, 'velScale');
        const speed = Math.hypot(a.end[0] - a.start[0], a.end[1] - a.start[1]) * k;
        ctx.fillText(`v = ${formatSpeed(speed, this.units())}`, tip[0] + 8, tip[1] - 8);
      }
    }
  }
}
