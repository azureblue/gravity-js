// Which GPU a page runs on. Browsers don't list GPUs: WebGPU takes a hint
// (high-performance, low-power, or the software fallback) and the browser
// picks; on Windows Chrome ignores the hint and uses the GPU it already uses
// for everything else (chrome://flags/#force-high-performance-gpu changes
// that). So the "GPU" select asks with each hint and lists the distinct GPUs
// that answer; choosing one reloads the page with Settings.gpu.adapter set.
import { Settings } from './settings.js';

const HINTS = [
  ['high-performance', { powerPreference: 'high-performance' }],
  ['low-power', { powerPreference: 'low-power' }],
  ['fallback', { forceFallbackAdapter: true }],
];

function describe(adapter) {
  const info = adapter.info ?? {};
  const raw = info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'GPU';
  const name = raw[0].toUpperCase() + raw.slice(1); // Chrome gives e.g. "intel gen-9"
  const software = adapter.isFallbackAdapter || info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(raw);
  return { key: [info.vendor, info.architecture, info.device, info.description, software].join('|'), name, software };
}

// The adapter for Settings.gpu.adapter.
export async function requestAdapter() {
  const hint = HINTS.find(([k]) => k === Settings.gpu.adapter)?.[1] ?? {};
  return (await navigator.gpu.requestAdapter(hint)) ?? navigator.gpu.requestAdapter();
}

// Fills the page's GPU select (id "adapter") with the distinct GPUs the hints
// give, the one in use selected.
export async function showAdapters(current) {
  const select = document.getElementById('adapter');
  if (!select) return;
  const mine = describe(current).key;
  const seen = new Map(); // GPU -> the first hint that gives it
  for (const [hint, opts] of HINTS) {
    const a = await navigator.gpu.requestAdapter(opts).catch(() => null);
    if (!a) continue;
    const d = describe(a);
    if (!seen.has(d.key)) seen.set(d.key, { hint, ...d });
  }
  if (!seen.has(mine)) seen.set(mine, { hint: Settings.gpu.adapter, ...describe(current) });
  for (const [key, g] of seen) {
    const label = g.software ? `Software (${g.name})` : g.name;
    select.add(new Option(label, g.hint, false, key === mine));
  }
  const real = [...seen.values()].filter((g) => !g.software).length;
  select.title = real > 1
    ? 'GPUs the browser offers (asked with each power preference). Switching reloads the page.'
    : 'The browser offers one GPU (plus software rendering, if listed). Browsers pick the GPU themselves; on Windows, chrome://flags/#force-high-performance-gpu makes Chrome use the discrete one.';
  // Chrome on Windows offers one GPU, whatever the hint: say how to switch.
  const windows = /Windows/.test(navigator.userAgentData?.platform ?? navigator.userAgent);
  if (real <= 1 && windows) {
    const note = document.createElement('div');
    note.className = 'gpu-note';
    note.style.cssText = 'color: #778; margin: -2px 0 6px; font-size: 11px;';
    note.textContent = 'Chrome uses one GPU on Windows. For the discrete one: chrome://flags/#force-high-performance-gpu, ' +
      'or Windows Settings → Display → Graphics → Chrome → High performance; then restart Chrome.';
    select.closest('.row')?.after(note);
  }
  select.addEventListener('change', () => {
    const params = new URLSearchParams(location.search);
    params.set('gpu.adapter', select.value);
    const preset = document.getElementById('preset')?.value;
    if (preset) params.set('scenario.preset', preset);
    location.search = params.toString();
  });
}
