// The solvers' view of the step control's clock (step_control.wgsl, src/stepcontrol.js):
// this step's dt (drift) and kick ((previous dt + dt) / 2).
struct StepClock {
  dt: f32,
  kick: f32,
};
