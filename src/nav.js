import './help.js'; // tooltips for the panel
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
