/**
 * All tunable settings in one place. Plain data only (JSON-compatible). The panels start from these values and change
 * the page's copy while it runs; this object stays as loaded.
 *
 * Any value can be overridden with a URL parameter named by its path, applied when this module is first imported:
 *   cpu-hhs.html?scenario.preset=solar&scenario.seed=7&cpuAdaptive.threads=4&display.trails=true
 *   bh.html?barnesHut.theta=0.5&scenarios.galaxy.dt=0.0005&tools.tool=galaxy
 * The text is read as the type of the default value: a number (1e-6 works), true/false or a string (quotes optional).
 * Unknown paths and values that don't fit are reported in the console and ignored.
 *
 * Masses are in solar masses, G = 1 (see presets.js).
 */
export const Settings = {
    scenario: {
        // the scenario a page starts with: galaxy, collision, protoplanetary, solar, collapse, debrisDisk, debrisCollapse,
        // empty (presets.js)
        preset: "galaxy",
        // seed of the generated bodies: the same seed gives the same bodies (on every page, at the same count);
        // 0: a new random seed on every reset
        seed: 0,
        // start paused (Space resumes)
        paused: false,
    },

    // Per scenario: the values a page switches to when the scenario is chosen (presets.js has the bodies).
    scenarios: {
        galaxy: {
            // time step; the slider starts here
            dt: 0.001,
            // Plummer softening length; the slider starts here
            softening: 0.02,
            // half the height of the view at the start (F fits it again), world units
            halfHeight: 1.3,
            // the speed that is drawn as the hottest color
            speedScale: 3.0,
            // adaptive page: η, each pair's step as a fraction of its free-fall or fly-by time
            eta: 0.05,
            // what the numbers mean (src/units.js): galactic (10 kpc, 50 Myr), solar (1 AU, 1 Sun),
            // cluster (10 pc, 1 Myr)
            units: "galactic",
        },
        collision: { dt: 0.002, softening: 0.02, halfHeight: 3.2, speedScale: 1.6, eta: 0.05, units: "galactic" },
        protoplanetary: { dt: 0.001, softening: 0.005, halfHeight: 2.4, speedScale: 1.7, eta: 0.02, units: "solar" },
        // AU, solar masses: one time unit is 1/(2π) year; dt 0.002 is ~0.12 days, ~230 steps per lunar orbit;
        // softening 1e-5 AU is ~1500 km
        solar: {
            dt: 0.002, softening: 1e-5, halfHeight: 6, speedScale: 1.2, eta: 0.01, units: "solar",
            // the all-pairs page starts in "heavy only" mode: the belts barely weigh anything
            heavyOnly: true,
        },
        collapse: { dt: 0.001, softening: 0.02, halfHeight: 1.3, speedScale: 2.0, eta: 0.05, units: "cluster" },
        // the galaxy and the cold collapse as debris (merging on contact), 10 AU across: dt and softening ×31.6 and
        // ×10 of theirs (the same dynamics in AU and solar masses)
        debrisDisk: { dt: 0.03, softening: 0.2, halfHeight: 13, speedScale: 0.95, eta: 0.05, units: "solar" },
        debrisCollapse: { dt: 0.03, softening: 0.2, halfHeight: 13, speedScale: 0.63, eta: 0.05, units: "solar" },
        // no bodies: add them with the tools
        empty: { dt: 0.001, softening: 0.01, halfHeight: 1.3, speedScale: 1.0, eta: 0.02, units: "solar" },
    },

    // The adaptive global step of the fixed-step pages (all but the two adaptive ones), src/stepcontrol.js:
    // every body takes the same step, η × the shortest time scale (free-fall or fly-by) of the pairs that matter.
    timeStep: {
        // on at the start (the panel's "Adaptive step"); off: always the time step slider's value
        adaptive: true,
        // η: the step as a share of a pair's time scale
        eta: 0.05,
        // energy budget of pairs with a particle or debris (dust): their step may be longer than η × their time
        // scale while a pass at that step changes the energy by at most energyAcc × G·M²/R, so dust doesn't
        // shorten the step. Pairs of planets, stars and black holes always take η.
        energyAcc: 1e-5,
        // the step never falls below this share of the time step slider (the slider's value is the largest step)
        minStep: 1e-5,
        // the step grows at most this many times per step (after an encounter, or from dt / 1024 at the start)
        growth: 2,
    },


    physics: {
        // gravitational constant; the slider starts here (the scenarios are made for 1)
        G: 1,
        // pairs of planets, stars and black holes are softened by the larger body's radius times this (the
        // "Body softening ×" slider; never less than the page's softening, which all other pairs use); 0: off
        bodySoftening: 1,
        // planets, stars and black holes that touch (closer than the sum of their radii) merge into one body
        // (mass, momentum and center of mass kept); particles and debris never merge
        collisions: true,
        // with collisions, debris also merges: into planets, stars and black holes it touches, and with other debris.
        // A debris body's collision radius is this × its radius at rock density (it stands for a swarm of rocks;
        // at ×1 they would almost never meet). Particles only merge into planets, stars and black holes.
        debrisSize: 100,
        // debris merges when closer than this share of its drawn (collision) size (the "Debris contact" slider; the
        // simulations are flat, so every
        // close pass in the plane is a hit, while in a real, thick disk only those that also line up in height are
        debrisContact: 0.5,
    },

    display: {
        // multiplies the brightness of every body
        brightness: 1,
        // point size: bodies are drawn this many times pointRadius (world units) and at least this many pixels
        size: 1.5,
        // physical radii of planets, stars and black holes are multiplied by this (1: true scale), see particles.wgsl
        sizeScale: 1,
        // keep the previous frames, fading
        trails: false,
        // the share of a trail kept per frame
        trailFade: 0.9,
        // world units per point size
        pointRadius: 0.0025,
        // brightness of one body at exposureBodies bodies: the image keeps about the same brightness at any count
        // (it goes with 1/√n, from 1024 bodies down it stays)
        exposure: 0.35,
        exposureBodies: 16384,
        // the panels (H toggles them)
        panels: true,
    },

    // The tools panel (tools.js): the tool selected at the start and each tool's starting values.
    tools: {
        // navigate, body, brush, galaxy
        tool: "navigate",
        body: {
            // a body preset by name (Earth, Jupiter, Sun, ...; see tools.js) or "" for type and mass below
            like: "",
            // star, planet, hole, debris, particle: only how it is drawn
            type: "star",
            // solar masses (whatever the scenario's units)
            mass: 0.1,
            // speed per world unit of drag
            velScale: 1,
        },
        brush: {
            type: "particle",
            // world units
            radius: 0.1,
            // bodies per second while dragging
            rate: 500,
            // solar masses each
            mass: 1e-5,
            // still, stroke (thrown along the stroke), swirl (around the brush)
            mode: "stroke",
            // stroke: × mouse speed; swirl: tangential speed at the brush edge
            amount: 1,
            // random velocity added to every body
            jitter: 0.02,
        },
        // radius and masses in the scenario's units (src/units.js): a galaxy's size follows the scenario's scale
        galaxy: {
            count: 2000,
            radius: 0.4,
            coreMass: 0.4,
            diskMass: 0.1,
            // 1: counter-clockwise, -1: clockwise
            spin: 1,
            velScale: 1,
        },
    },

    // index.html: WebGPU all pairs
    allPairs: {
        count: 16384,
        // steps per frame (with autoSteps: at most)
        substeps: 4,
        // autoSteps: as many steps per frame as fit in this many ms of GPU time
        budget: 10,
        autoSteps: true,
        // the kernel: "auto" (timed on this GPU) or workgroup size × bodies per thread, e.g. "256x1"
        kernel: "auto",
    },

    // bh.html: WebGPU Barnes–Hut
    barnesHut: {
        count: 32768,
        substeps: 4,
        budget: 10,
        autoSteps: true,
        // opening angle
        theta: 0.8,
        // auto, ropes, stack, group
        traversal: "auto",
    },

    // pm.html: WebGPU particle-mesh
    particleMesh: {
        count: 262144,
        // cells per side: 256, 512, 1024
        grid: 512,
        substeps: 4,
        budget: 10,
        autoSteps: true,
        // the grid covers a square this many times the scenario's view height
        boxScale: 1.6,
    },

    // treepm.html: WebGPU TreePM
    treePm: {
        count: 65536,
        // cells per side of the long-range grid: 128, 256, 512
        grid: 256,
        substeps: 4,
        budget: 10,
        autoSteps: true,
        // opening angle of the short-range walk
        theta: 0.8,
        boxScale: 1.6,
    },

    // webgl.html: WebGL2 all pairs (runs where WebGPU doesn't, e.g. phones)
    webgl: {
        count: 4096,
        // steps per frame (with autoSteps: at most)
        substeps: 4,
        // autoSteps: as many steps per frame as fit in this many ms of GPU time (measured with the timer
        // extension; without it, steps are added while the frame rate holds)
        budget: 10,
        autoSteps: true,
    },

    // cpu.html: WebAssembly all pairs
    cpuAllPairs: {
        count: 4096,
        // workers; 0: one per logical core
        threads: 0,
        // steps per frame, at most
        substeps: 4,
    },

    // cpu-bh.html: WebAssembly Barnes–Hut
    cpuBarnesHut: {
        count: 65536,
        threads: 0,
        substeps: 4,
        theta: 0.8,
    },

    // hhs.html: the adaptive (hierarchical) integrator on the GPU, src/hhs
    gpuAdaptive: {
        count: 16384,
        // adaptive or fixed
        integrator: "adaptive",
        energyAcc: 1e-6,
        // opening angle of level 0's tree
        theta: 0.5,
        // base steps per frame (with autoSteps: at most)
        substeps: 4,
        // autoSteps: as many base steps per frame as fit in this many ms of GPU time
        budget: 12,
        autoSteps: true,
        maxDepth: 40,
        // tree nodes of at most this many bodies are summed body by body when opened (1: plain nodes;
        // measured fastest, and as accurate)
        leafSize: 1,
        // level 0 uses a tree from this many bodies (fewer: direct sums)
        treeMin: 2048,
        // levels dispatched one kernel at a time before the single-workgroup kernel takes the rest;
        // 0: chosen from the measured level sizes
        levels: 0,
        // the energy drift is shown up to this many bodies (an O(n²) sum on the CPU, from a read-back state)
        energyMaxBodies: 2048,
    },

    // cpu-hhs.html: the adaptive (hierarchical) integrator in WebAssembly, src/integrator/hhs.hpp
    cpuAdaptive: {
        count: 16384,
        // threads of the tree walks; 0: one per logical core (1 without cross-origin isolation)
        threads: 0,
        // adaptive or fixed
        integrator: "adaptive",
        // energy budget ε: a pair's steps are refined until its energy error stays below ε × G·M²/R (0: off)
        energyAcc: 1e-6,
        // opening angle of the trees
        theta: 0.5,
        // base steps per frame, at most
        substeps: 2,
        // deepest step level: the smallest step is dt / 2^maxDepth
        maxDepth: 40,
        // sets of at least this many bodies use a tree, smaller ones direct sums
        treeMin: 64,
        // bodies per tree walk (one walk serves a group of nearby bodies)
        groupSize: 32,
        // bodies per tree leaf
        leafSize: 8,
        // ms of stepping per request to the worker
        frameBudget: 30,
        // the energy drift is shown up to this many bodies (it is an O(n²) sum)
        energyMaxBodies: 4096,
    },
};

/**
 * A page's settings as one flat object (its panel state): the scenario, physics, display and the page's own group.
 * dt, softening and η start from the scenario's.
 * @param {string} page a group of Settings: allPairs, barnesHut, ...
 */
export function pageSettings(page) {
    const { preset, paused } = Settings.scenario;
    const scenario = Settings.scenarios[preset];
    return {
        preset,
        dt: scenario.dt,
        softening: scenario.softening,
        eta: scenario.eta,
        adaptive: Settings.timeStep.adaptive,
        ...Settings.physics,
        ...Settings.display,
        ...Settings[page],
        paused,
    };
}

/** threads: 0 means one per logical core */
export function threadCount(threads, cores) {
    return threads > 0 ? Math.min(threads, cores) : cores;
}

/** a new seed for the scenario's bodies: Settings.scenario.seed, or a random one if that is 0 */
export function scenarioSeed() {
    return Settings.scenario.seed || (Math.random() * 2 ** 31) | 0;
}

/**
 * Shows a value in a select; an option is added if it has none with this value (a count from a URL parameter, say).
 * @param {HTMLSelectElement} select
 * @param {any} value
 */
export function selectValue(select, value) {
    const text = String(value);
    if (![...select.options].some((o) => o.value === text)) select.add(new Option(text, text));
    select.value = text;
}

/**
 * Reads a URL parameter value as the type of the current (default) value.
 * @returns {any} the value, or undefined if the text doesn't fit the type
 */
function parseAs(text, current) {
    if (typeof current === "boolean")
        return text === "true" || text === "" ? true : text === "false" ? false : undefined;
    if (typeof current === "number") {
        const value = Number(text);
        return text.trim() === "" || Number.isNaN(value) ? undefined : value;
    }
    if (typeof current === "string")
        return /^(["']).*\1$/.test(text) ? text.slice(1, -1) : text;
    return undefined;
}

/**
 * The parent object and current value of a setting path, or null if there's no such setting (a group isn't one).
 * @param {string} path
 */
function findSetting(path) {
    const keys = path.split(".");
    const key = keys.pop();
    let parent = Settings;
    for (const k of keys) {
        parent = Object.hasOwn(parent, k) ? parent[k] : undefined;
        if (typeof parent !== "object" || parent === null)
            return null;
    }
    if (!Object.hasOwn(parent, key) || typeof parent[key] === "object")
        return null;
    return { parent, key, current: parent[key] };
}

/**
 * Applies the parameters whose names are setting paths (contain a dot); other parameters are left alone.
 * @param {URLSearchParams} params
 */
function applyUrlParams(params) {
    for (const [path, text] of params) {
        if (!path.includes("."))
            continue;
        const setting = findSetting(path);
        if (setting === null) {
            console.warn(`Settings: no setting "${path}", URL parameter ignored`);
            continue;
        }
        const value = parseAs(text, setting.current);
        if (value === undefined) {
            console.warn(`Settings: "${text}" doesn't fit ${path} (default ${JSON.stringify(setting.current)}), URL parameter ignored`);
            continue;
        }
        setting.parent[setting.key] = value;
    }
    if (!Object.hasOwn(Settings.scenarios, Settings.scenario.preset)) {
        console.warn(`Settings: no scenario "${Settings.scenario.preset}", using galaxy`);
        Settings.scenario.preset = "galaxy";
    }
}

applyUrlParams(new URLSearchParams(self.location.search));
