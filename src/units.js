// Real units for the simulation's numbers. Every solver works with G = 1; a
// unit system says what "1" is in mass and length, and time follows:
// T = sqrt(L^3 / (G M)). Each scenario names its system (Settings.scenarios.*.units).
const G = 6.6743e-11;             // m^3 kg^-1 s^-2
const SUN = 1.98841e30;           // kg
const AU = 1.495978707e11;        // m
const PC = 3.0856775814913673e16; // m
const YEAR = 365.25 * 86400;      // s (Julian)
const EARTH = 3.0035e-6, JUPITER = 9.5479e-4, MOON = 3.6943e-8; // solar masses

// A unit system from its length and either its mass or its time (the third follows).
function system(name, lengthM, { massSun, timeS }) {
  if (timeS !== undefined) massSun = lengthM ** 3 / (G * timeS * timeS) / SUN;
  const time = timeS ?? Math.sqrt(lengthM ** 3 / (G * massSun * SUN)); // s
  return {
    name,
    length: lengthM,          // m per length unit
    lengthAU: lengthM / AU,   // AU per length unit (the renderer's physical radii)
    mass: massSun,            // solar masses per mass unit
    time,                     // s per time unit
    speed: lengthM / time,    // m/s per velocity unit
  };
}

export const UNITS = {
  // planetary systems: 1 AU, 1 Sun (one time unit is 1/2π year, ~58 days; the Sun
  // being 1 matters more here than a round time)
  solar: system('solar', AU, { massSun: 1 }),
  // galaxies: 10 kpc, 50 Myr (so 8.9e10 Suns, ~196 km/s per velocity unit)
  galactic: system('galactic', 10e3 * PC, { timeS: 50e6 * YEAR }),
  // star-forming clouds and clusters: 10 pc, 1 Myr (so 2.2e5 Suns, ~9.8 km/s)
  cluster: system('cluster', 10 * PC, { timeS: 1e6 * YEAR }),
};

const num = (v) => {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2).replace('e+', 'e').replace('e-', 'e−');
  return a >= 100 ? v.toFixed(0) : String(Number(v.toPrecision(3))); // 50, not 50.0
};

// A length in simulation units, in the most readable unit.
export function formatLength(x, u) {
  const [div, name] = lengthUnit(Math.abs(x) * u.length);
  return `${num((x * u.length) / div)} ${name}`;
}

// The unit a length of `m` meters reads best in: [meters per unit, name].
function lengthUnit(m) {
  if (m < 1e8) return [1e3, 'km'];
  if (m < 0.01 * PC) return [AU, 'AU'];
  if (m < 1e3 * PC) return [PC, 'pc'];
  return [1e3 * PC, 'kpc'];
}

// A round length (1, 2 or 5 x 10^k in a readable unit) no longer than `x`
// simulation units: { length (simulation units), label }. For scale bars.
export function roundLength(x, u) {
  const m = x * u.length;
  const [div, name] = lengthUnit(m);
  const v = m / div;
  const p = 10 ** Math.floor(Math.log10(v));
  const nice = [5, 2, 1].map((f) => f * p).find((c) => c <= v) ?? p;
  const text = nice >= 1 ? nice.toLocaleString('en-US') : String(Number(nice.toPrecision(1)));
  return { length: (nice * div) / u.length, label: `${text} ${name}` };
}

// A duration in simulation units.
export function formatDuration(t, u) {
  const s = Math.abs(t) * u.time;
  const y = t * u.time / YEAR;
  if (s < 3600) return `${num(t * u.time / 60)} min`;
  if (s < 2 * 86400) return `${num(t * u.time / 3600)} h`;
  if (s < YEAR) return `${num(t * u.time / 86400)} days`;
  if (Math.abs(y) < 1e3) return `${num(y)} yr`;
  if (Math.abs(y) < 1e6) return `${num(y / 1e3)} kyr`;
  if (Math.abs(y) < 1e9) return `${num(y / 1e6)} Myr`;
  return `${num(y / 1e9)} Gyr`;
}

// Simulated time per second of real time (rate in time units per second).
export function formatRate(rate, u) {
  return `${formatDuration(rate, u)}/s`;
}

// A speed in simulation units, in km/s.
export function formatSpeed(v, u) {
  return `${num(v * u.speed / 1e3)} km/s`;
}

// A mass in solar masses, in the most familiar unit: Moons, Earths up to
// Saturn, Jupiters up to the hydrogen-burning limit (0.08 Suns), then Suns.
export function formatMassSun(m) {
  const [name, unit] = m < 0.05 * EARTH ? ['Moon', MOON] : m < 110 * EARTH ? ['Earth', EARTH] : m < 0.08 ? ['Jupiter', JUPITER] : ['Sun', 1];
  const v = m / unit;
  const text = v >= 1e5 ? v.toExponential(1).replace('e+', 'e') : v >= 100 ? Math.round(v).toLocaleString() : v >= 9.95 ? v.toFixed(0) : v >= 0.995 ? v.toFixed(1) : v.toPrecision(2);
  return `${text} ${name}${text === '1.0' ? '' : 's'}`;
}

// A mass in simulation units.
export function formatMass(m, u) {
  return formatMassSun(m * u.mass);
}
