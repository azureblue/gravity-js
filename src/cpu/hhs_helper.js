// A helper thread of the hierarchical integrator (hhs_threads.wasm): takes
// tree-walk jobs from the shared memory until it is terminated.
onmessage = (e) => {
  const { module, memory, t } = e.data;
  const ex = new WebAssembly.Instance(module, { env: { memory } }).exports;
  ex.__stack_pointer.value = Number(ex.stack_top(t)); // own stack (grows down)
  postMessage({ type: 'ready' });
  ex.helper_loop(t); // blocks; never returns
};
