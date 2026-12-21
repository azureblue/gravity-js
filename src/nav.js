import './help.js'; // tooltips for the panel
import { Settings } from './settings.js';

// Phones and small windows: the panels would cover the simulation, so they start hidden
// (unless the URL says display.panels), and a button shows and hides them (the H key
// does the same on a keyboard; narrow screens show one panel at a time).
const narrow = matchMedia('(max-width: 700px)').matches;
const touch = matchMedia('(pointer: coarse)').matches;
if (narrow && !new URLSearchParams(location.search).has('display.panels')) Settings.display.panels = false;
if (narrow || touch) {
  const b = document.createElement('button');
  b.textContent = '☰';
  b.title = 'Show or hide the panels (H)';
  b.style.cssText = 'position:fixed;left:10px;bottom:10px;z-index:20;width:44px;height:44px;font-size:20px;'
    + 'background:rgba(38,42,54,0.85);color:#eee;border:1px solid #3a3f4e;border-radius:8px;cursor:pointer;';
  b.addEventListener('click', () => {
    const panel = document.getElementById('panel');
    const tools = document.getElementById('tools');
    if (!narrow || !tools) {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'h' }));
      return;
    }
    // narrow: one panel at a time (they would overlap): settings, then tools, then none
    const showPanel = panel.classList.contains('hidden') && tools.classList.contains('hidden');
    const showTools = !panel.classList.contains('hidden');
    panel.classList.toggle('hidden', !showPanel);
    tools.classList.toggle('hidden', !showTools);
  });
  document.body.appendChild(b);
}
// The "Simulation" drop-down at the top of every page's panel: switches to
// another page (solver), keeping the URL's settings and the current scenario.
const PAGES = [
  ['GPU · WebGPU', [
    ['index.html', 'All pairs'],
    ['bh.html', 'Barnes–Hut'],
    ['pm.html', 'Particle-mesh'],
    ['treepm.html', 'TreePM'],
    ['hhs.html', 'Adaptive steps'],
  ]],
  ['WebGL2 · runs without WebGPU', [
    ['webgl.html', 'All pairs'],
  ]],
  ['CPU · WebAssembly', [
    ['cpu.html', 'All pairs'],
    ['cpu-bh.html', 'Barnes–Hut'],
    ['cpu-hhs.html', 'Adaptive steps'],
  ]],
];

const select = document.getElementById('sim');
const here = location.pathname.split('/').pop() || 'index.html';
for (const [group, pages] of PAGES) {
  const g = document.createElement('optgroup');
  g.label = group;
  for (const [file, name] of pages) g.appendChild(new Option(`${name} (${group.split(' ')[0]})`, file, false, file === here));
  select.appendChild(g);
}
select.addEventListener('change', () => {
  const params = new URLSearchParams(location.search);
  const preset = document.getElementById('preset')?.value;
  if (preset) params.set('scenario.preset', preset);
  const query = params.toString();
  location.href = select.value + (query ? `?${query}` : '');
});
