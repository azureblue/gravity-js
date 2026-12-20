// Loads WGSL from .wgsl files.
//
// - `#include "relative/path.wgsl"` on its own line inlines another file (once
//   per shader; later includes of the same file are dropped).
// - Values chosen in JavaScript (workgroup sizes, grid size, kernel variant) are
//   prepended as WGSL constants by withConsts(), so shader files stay plain WGSL.
const texts = new Map();

function fetchText(url) {
  const key = String(url);
  if (!texts.has(key)) {
    texts.set(key, fetch(key).then((r) => {
      if (!r.ok) throw new Error(`Failed to load shader ${key}: ${r.status}`);
      return r.text();
    }));
  }
  return texts.get(key);
}

// url: absolute URL or URL object (use new URL('./x.wgsl', import.meta.url)).
export async function loadWGSL(url, included = new Set()) {
  const text = await fetchText(url);
  const out = [];
  for (const line of text.split('\n')) {
    const m = /^\s*#include\s+"([^"]+)"\s*$/.exec(line);
    if (!m) {
      out.push(line);
      continue;
    }
    const dep = new URL(m[1], url);
    if (included.has(dep.href)) continue;
    included.add(dep.href);
    out.push(await loadWGSL(dep, included));
  }
  return out.join('\n');
}

// Prepends `const NAME: u32 = Vu;` (non-negative integers) or `const NAME: f32 = V;`.
export function withConsts(code, consts) {
  const decls = Object.entries(consts).map(([name, v]) =>
    Number.isInteger(v) && v >= 0 ? `const ${name}: u32 = ${v}u;` : `const ${name}: f32 = ${Number(v).toFixed(9)};`);
  return `${decls.join('\n')}\n${code}`;
}
