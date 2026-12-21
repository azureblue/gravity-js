// Help for everything in the left panel: every control, the buttons, and each line of the
// stats. Shown in a tooltip on hover (quicker and easier to read than the browser's own).
// Loaded on every page by nav.js; texts that differ between pages are keyed by page file.

const here = location.pathname.split('/').pop() || 'index.html';
const ADAPTIVE_PAGE = here === 'hhs.html' || here === 'cpu-hhs.html';
const CPU_PAGE = here.startsWith('cpu');

// text, or { page: text, default: text }
const CONTROLS = {
  sim: 'Which solver computes gravity. They differ in speed and accuracy, not in physics: '
    + 'All pairs is exact (every body pulls on every other); Barnes–Hut, particle-mesh and TreePM '
    + 'approximate distant bodies to handle many more; Adaptive steps resolves close passes precisely. '
    + 'WebGL2 runs where WebGPU doesn\'t (most phones). Switching keeps the scenario.',
  preset: 'The starting system. Each has its own units: the solar system in AU and days, galaxies in '
    + 'kiloparsecs and millions of years, the cloud collapse in parsecs.',
  count: 'How many bodies. Cost grows with it: on All pairs with the square of it.',
  mode: 'All pairs: every body pulls on every other (exact, cost N²). '
    + 'Heavy only: only the heavy bodies (stars, planets, galaxy cores: more than 50× a typical body) pull; '
    + 'the light ones feel them but pull on nothing, not even on each other. Much faster for huge counts. '
    + 'Bodies you add with the brush are usually light: in this mode they don\'t attract anything.',
  dt: {
    default: 'How far the simulation moves time in one step. Larger is faster but less accurate: an orbit '
      + 'needs dozens of steps per turn. With Adaptive step on, this is the largest step; close passes take shorter ones.',
    adaptive: 'The base step. The adaptive integrator splits it as finely as each close pair needs '
      + '(down to 2⁻⁴⁰ of it); everything else takes the whole step.',
  },
  adaptive: 'On: every step is chosen from what is happening. While planets, stars or black holes pass close, '
    + 'all bodies take shorter steps, so nothing gets flung out; afterwards the step grows back to the Time step. '
    + 'Dust and galaxy particles never shorten it. Off: always the Time step (fast, but close passes can eject bodies). '
    + 'The stats show the current step.',
  substeps: {
    default: 'Simulation steps per displayed frame: more is faster simulated time. With Auto steps on, this is the most.',
    cpu: 'At most this many steps per displayed frame (fewer if the CPU is too slow for them).',
  },
  budget: {
    default: 'With Auto steps on: run only as many steps per frame as fit in this much GPU time. '
      + 'Leave headroom (~10 ms at 60 Hz) or frames get dropped.',
    'webgl.html': 'With Auto steps on: run only as many steps per frame as fit in this much GPU time, where the '
      + 'browser can measure it (the stats show "Step cost"). Phones usually can\'t: then steps are added while '
      + 'the frame rate holds, and this has no effect.',
  },
  auto: {
    default: 'Choose the number of steps per frame from the measured GPU time (see GPU budget), so the picture stays smooth.',
    'webgl.html': 'Choose the number of steps per frame automatically: from the measured GPU time where possible, '
      + 'otherwise one more step at a time while the frame rate holds.',
  },
  softening: 'Smooths gravity at very short distances: bodies closer than this pull less than 1/r² would say. '
    + 'Without it two point masses could pass arbitrarily close and get infinite pulls. '
    + 'Galaxies use a large value (a particle stands for many stars); the solar system a tiny one (~1500 km). Log scale.',
  bodySoftening: 'Softening of pairs of real bodies (planets, stars, black holes): such a pair is softened by the '
    + 'larger body\'s radius times this (never less than Softening). Gravity really weakens inside a body, so two suns '
    + 'passing through each other pull like overlapping spheres instead of point masses, and close passes don\'t slow '
    + 'the simulation below what the bodies\' sizes allow. Other pairs (particles, debris) use Softening. 0: off.',
  collisions: 'Planets, stars and black holes that touch (closer than the sum of their radii, as drawn at Size ×1) '
    + 'merge into one body: masses add, momentum and the center of mass are kept. The type is the heavier one\'s, or '
    + 'the higher type if their masses are within 2× (a planet hitting a star stays a star; anything hitting a black hole '
    + 'becomes one). Debris and particles that end up inside one are swallowed, and debris merges with debris (see Debris '
    + 'size ×). Particles never merge with each other (a galaxy\'s particles stand for clouds of stars).',
  debrisSize: {
    default: 'With Merge on contact: the collision size of debris, as a multiple of its size at rock density. Debris '
      + 'touching heavier debris merges into it (it can grow into a planet), and debris and particles inside a planet, star '
      + 'or black hole are swallowed. A debris body stands for a swarm of rocks, so its collision size is a choice: at ×1 '
      + 'they would almost never meet. How far it must overlap to merge: Debris contact. Log scale.',
    'webgl.html': 'With Merge on contact: the collision size of debris (a multiple of its size at rock density) when a planet, '
      + 'star or black hole swallows it. In WebGL2 debris doesn\'t merge with other debris (that needs a neighbor search '
      + 'WebGL2 has no good way to do). Log scale.',
  },
  debrisContact: 'With Merge on contact: how far debris must overlap before it merges, as a share of its drawn size '
    + '(100%: as soon as the blobs touch; 50%: once the centers are within half the sizes). The simulation is flat, so every '
    + 'close pass in the plane counts as a hit, while in a real, thick disk most would miss in height: below 100% makes up '
    + 'for that. Lower: slower growth. Also for debris falling into planets and stars.',
  G: 'The strength of gravity. The scenarios are made for 1; more makes everything orbit faster (and fall together).',
  brightness: 'How bright each body is drawn.',
  size: 'How large bodies are drawn, in pixels (at least).',
  sizeScale: 'Physical radii of planets, stars and black holes are multiplied by this. ×1 is true scale: '
    + 'real bodies are tiny next to their orbits, so they are drawn at a minimum size that still grows with mass. Drawing only.',
  trails: 'Keep the previous frames, fading, so bodies draw their paths. (T)',
  trailFade: 'How long trails last: the share of the picture kept each frame.',
  kernel: 'How the GPU work is split (workgroup size × bodies per thread). Auto times every variant on this GPU '
    + 'for a few frames and keeps the fastest. Speed only.',
  traversal: 'How the tree is walked. Auto times them and keeps the fastest. Ropes and Stack: each body walks alone. '
    + 'Group: 64 nearby bodies walk together (more accurate at the same θ).',
  theta: {
    default: 'Accuracy of the tree (Barnes–Hut): a distant group of bodies is treated as one mass when it looks '
      + 'smaller than θ (size / distance). Smaller is more accurate and slower; 0.5–0.8 is typical '
      + '(about 0.5–1% force error).',
    'treepm.html': 'Accuracy of the short-range tree walk (see Barnes–Hut): smaller is more accurate and slower. '
      + 'Distant forces come from the grid.',
    adaptive: 'Accuracy of the tree used for the pull of distant bodies: smaller is more accurate and slower. '
      + 'Close pairs are always summed exactly.',
  },
  grid: {
    default: 'Cells per side of the mesh. Mass is spread onto it and gravity solved with an FFT; '
      + 'forces are smoothed below about 2 cells. Finer is more accurate and slower. '
      + 'Heavy bodies (stars, planets, cores) are always computed exactly.',
    'treepm.html': 'Cells per side of the mesh for distant forces. Nearby forces come from the tree, '
      + 'so the mesh can be coarse.',
  },
  threads: {
    default: 'CPU threads (Web Workers), each computing a share of the bodies. 0 in the settings means one per core.',
    'cpu-hhs.html': 'Threads for the tree walks (needs the page served with cross-origin isolation, e.g. serve.py).',
  },
  integrator: 'Adaptive: every pair gets its own step from how fast it orbits or passes; bodies that need short steps '
    + 'are split off and stepped finely among themselves, so close passes are exact without slowing the rest. '
    + 'Fixed step: one step for all (for comparison).',
  eta: 'Accuracy of the adaptive steps: each pair\'s step is η × its orbit (free-fall) or fly-by time. '
    + 'Smaller is more accurate and slower; galaxies run well at ~0.05, few-body systems at ~0.01.',
  energyAcc: 'Energy accuracy: heavy pairs get steps fine enough that a pass changes the total energy by less than '
    + 'ε × the system\'s energy scale. Light particles are hardly affected; two suns passing are. Log scale.',
  reset: 'Start the scenario again (R).',
  pause: 'Stop or resume the simulation (Space).',
  fit: 'Move the view back to the whole scenario (F).',
};

// Stats lines, by their label.
const STATS = {
  FPS: 'Frames per second with new simulation state. On the CPU pages, the screen\'s rate is shown separately.',
  Dropped: 'Frames that took more than 1.5× the display interval (visible stutter).',
  Bodies: 'Bodies in the simulation (and how many of them attract, in Heavy only mode; how many merged into others '
    + 'on contact since the start: they keep their place in memory, massless and not drawn, and still cost a little).',
  'Steps/s': 'Simulation steps per second of real time.',
  Interactions: 'Body–body pulls computed per second (or their equivalent): the solver\'s raw speed.',
  'GPU compute': 'GPU time spent on the simulation per frame.',
  'GPU timing': 'This GPU or browser doesn\'t offer timestamps, so GPU times (and Auto steps) are unavailable.',
  'GPU render': 'GPU time spent drawing per frame.',
  'GPU busy': 'How much of each frame the GPU is working. Near 100%, frames get dropped.',
  'Step cost': 'GPU time of one simulation step.',
  'Step time': 'Wall-clock time of one step (all threads).',
  Kernel: 'The GPU kernel variant in use (Auto: measuring, then the fastest).',
  Step: 'The current time step. "(max)": the Time step slider\'s value; a percentage: shortened for a close pass of '
    + 'heavy bodies; "(fixed)": Adaptive step is off.',
  'Sim time': 'Simulated time since the start, in the scenario\'s units.',
  'Sim speed': 'Simulated time per second of real time.',
  'Per body': 'Pulls computed per body per step: how much the tree saves over all pairs (= number of bodies).',
  Variant: 'The tree-walk variant in use (Auto: measuring, then the fastest).',
  Traversal: 'The tree walk in use (Auto: measuring, then the fastest).',
  Threads: 'Threads working on a step.',
  Grid: 'Mesh size and cell size.',
  'Split rs': 'Where the mesh hands over to the tree: forces from beyond the cutoff come only from the mesh.',
  'Short range': 'Pulls computed by the tree per body per step.',
  'Short walk': 'The short-range walk variant in use.',
  'GPU tree': 'GPU time to build the tree (first step of the frame).',
  'GPU force': 'GPU time of the tree walk and integration.',
  'GPU forces': 'GPU time of the forces and integration.',
  'GPU deposit': 'GPU time to spread mass onto the mesh.',
  'GPU FFT': 'GPU time of the FFT solve for the potential.',
  'GPU short': 'GPU time of the short-range tree walk.',
  'GPU step': 'GPU time of one base step.',
  'Fast sets': 'Bodies split off for finer steps, per level (the largest set).',
  'Fast bodies': 'Bodies that took finer steps, per base step.',
  Levels: 'How many times the step was halved for the fastest pair.',
  'Stack full': 'The deep-level kernel ran out of room this many times (results then less accurate).',
  'Energy drift': 'Relative change of the total energy since the start: the integrator\'s accuracy '
    + '(exact physics conserves it; adding bodies changes it).',
};

function textFor(entry) {
  if (typeof entry === 'string') return entry;
  return entry[here] ?? (ADAPTIVE_PAGE ? entry.adaptive : undefined) ?? (CPU_PAGE ? entry.cpu : undefined) ?? entry.default;
}

// ---------- tooltip ----------
const tip = document.createElement('div');
tip.style.cssText = 'position:fixed;z-index:50;max-width:300px;padding:7px 9px;border-radius:6px;'
  + 'background:rgba(28,31,42,0.97);border:1px solid rgba(255,255,255,0.14);color:#dde;font:12px/1.45 system-ui,sans-serif;'
  + 'box-shadow:0 4px 14px rgba(0,0,0,0.4);pointer-events:none;display:none;white-space:normal;';
document.body.appendChild(tip);
let timer = 0;
function show(text, x, y) {
  clearTimeout(timer);
  if (!text) return hide();
  timer = setTimeout(() => {
    tip.textContent = text;
    tip.style.display = 'block';
    const panel = document.getElementById('panel')?.getBoundingClientRect();
    const left = panel ? panel.right + 8 : x + 14;
    const h = tip.offsetHeight;
    tip.style.left = `${left}px`;
    tip.style.top = `${Math.max(6, Math.min(y - 12, innerHeight - h - 6))}px`;
  }, 250);
}
function hide() {
  clearTimeout(timer);
  tip.style.display = 'none';
}

// ---------- controls ----------
for (const [id, entry] of Object.entries(CONTROLS)) {
  const el = document.getElementById(id);
  if (!el || !el.closest('#panel')) continue;
  const text = textFor(entry);
  // the whole row (label + control + value), or the button
  const target = el.tagName === 'BUTTON' ? el : el.closest('.row') ?? el;
  for (const t of [target, ...target.querySelectorAll('[title]')]) t.removeAttribute('title'); // no double tooltips
  target.addEventListener('mouseenter', () => show(text, 0, target.getBoundingClientRect().top));
  target.addEventListener('mouseleave', hide);
}

// ---------- stats: the line under the pointer ----------
const stats = document.getElementById('stats');
if (stats) {
  stats.addEventListener('mousemove', (e) => {
    const lines = stats.textContent.split('\n');
    const style = getComputedStyle(stats);
    const top = stats.getBoundingClientRect().top + parseFloat(style.paddingTop) + parseFloat(style.borderTopWidth);
    const lineHeight = stats.clientHeight > 0
      ? (stats.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)) / Math.max(lines.length, 1)
      : 16;
    const k = Math.floor((e.clientY - top) / lineHeight);
    const line = lines[k] ?? '';
    // the longest label the line starts with ("Step" is also the start of "Steps/s")
    const label = Object.keys(STATS).filter((key) => line.startsWith(key) && !/\w/.test(line[key.length] ?? ' '))
      .sort((x, y) => y.length - x.length)[0];
    const text = label && STATS[label];
    if (text === stats.dataset.tip) return;
    stats.dataset.tip = text ?? '';
    if (text) show(`${label}: ${text}`, e.clientX, e.clientY);
    else hide();
  });
  stats.addEventListener('mouseleave', () => {
    stats.dataset.tip = '';
    hide();
  });
}
