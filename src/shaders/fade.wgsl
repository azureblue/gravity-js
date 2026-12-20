// Used with blend (src: zero, dst: constant) to fade the HDR buffer for trails.
#include "fullscreen.wgsl"

@fragment
fn fs() -> @location(0) vec4f { return vec4f(0.0); }
