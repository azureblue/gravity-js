# Same toolchain setup as test-world/src/mesh/cpp: freestanding clang -> wasm32 + SIMD128.
all: nbody.wasm bh.wasm bh_shared.wasm hhs.wasm hhs_threads.wasm

nbody.wasm: nbody.cpp simd.hpp
	clang --target=wasm32 \
	-O3 -msimd128 \
	-std=c++20 \
	-ffreestanding -fno-builtin \
	-fno-exceptions -fno-rtti \
	-fno-threadsafe-statics \
	-fno-stack-protector \
	-nostdlib -nostdinc++ \
	-Wl,--import-memory \
	-Wl,--export=step \
	-Wl,--export=__heap_base \
	-Wl,--no-entry \
	-Wl,--strip-all \
	nbody.cpp -o nbody.wasm

bh.wasm: bh.cpp simd.hpp
	clang --target=wasm32 \
	-O3 -msimd128 \
	-std=c++20 \
	-ffreestanding -fno-builtin \
	-fno-exceptions -fno-rtti \
	-fno-threadsafe-statics \
	-fno-stack-protector \
	-nostdlib -nostdinc++ \
	-Wl,--import-memory \
	-Wl,--export=workspace_bytes \
	-Wl,--export=build \
	-Wl,--export=forces \
	-Wl,--export=prepare \
	-Wl,--export=ctx_bytes \
	-Wl,--export=kick_drift \
	-Wl,--export=__heap_base \
	-Wl,--no-entry \
	-Wl,--strip-all \
	bh.cpp -o bh.wasm

# Same kernel for one memory shared by all workers (needs cross-origin isolation:
# serve.py). Each worker sets its own __stack_pointer (stacks would overlap otherwise).
bh_shared.wasm: bh.cpp simd.hpp
	clang --target=wasm32 \
	-O3 -msimd128 -matomics -mbulk-memory \
	-std=c++20 \
	-ffreestanding -fno-builtin \
	-fno-exceptions -fno-rtti \
	-fno-threadsafe-statics \
	-fno-stack-protector \
	-nostdlib -nostdinc++ \
	-Wl,--import-memory \
	-Wl,--shared-memory \
	-Wl,--max-memory=1073741824 \
	-Wl,--export=workspace_bytes \
	-Wl,--export=build \
	-Wl,--export=forces \
	-Wl,--export=prepare \
	-Wl,--export=ctx_bytes \
	-Wl,--export=kick_drift \
	-Wl,--export=__heap_base \
	-Wl,--export=__stack_pointer \
	-Wl,--no-entry \
	-Wl,--strip-all \
	bh.cpp -o bh_shared.wasm

# The hierarchical integrator (individual time steps, src/integrator), float precision.
hhs.wasm: hhs_wasm.cpp ../integrator/hhs.hpp ../integrator/hhs_core.hpp ../integrator/tree.hpp
	clang --target=wasm32 \
	-O3 -msimd128 \
	-std=c++20 \
	-ffreestanding -fno-builtin \
	-fno-exceptions -fno-rtti \
	-fno-threadsafe-statics \
	-fno-stack-protector \
	-nostdlib -nostdinc++ \
	-Wl,--import-memory \
	-Wl,--export=setup \
	-Wl,--export=set_params \
	-Wl,--export=load \
	-Wl,--export=store \
	-Wl,--export=count -Wl,--export=radii \
	-Wl,--export=energy \
	-Wl,--export=step \
	-Wl,--export=leapfrog \
	-Wl,--export=__heap_base \
	-Wl,--no-entry \
	-Wl,--strip-all \
	hhs_wasm.cpp -o hhs.wasm

# The same with threads: one shared memory, helper workers for the tree walks.
hhs_threads.wasm: hhs_wasm.cpp ../integrator/hhs.hpp ../integrator/hhs_core.hpp ../integrator/tree.hpp
	clang --target=wasm32 \
	-O3 -msimd128 -matomics -mbulk-memory \
	-DHHS_THREADS \
	-std=c++20 \
	-ffreestanding -fno-builtin \
	-fno-exceptions -fno-rtti \
	-fno-threadsafe-statics \
	-fno-stack-protector \
	-nostdlib -nostdinc++ \
	-Wl,--import-memory \
	-Wl,--shared-memory \
	-Wl,--max-memory=2147483648 \
	-Wl,--export=setup \
	-Wl,--export=set_params \
	-Wl,--export=load \
	-Wl,--export=store \
	-Wl,--export=count -Wl,--export=radii \
	-Wl,--export=energy \
	-Wl,--export=step \
	-Wl,--export=leapfrog \
	-Wl,--export=set_threads \
	-Wl,--export=helper_loop \
	-Wl,--export=stack_top \
	-Wl,--export=__heap_base \
	-Wl,--export=__stack_pointer \
	-Wl,--no-entry \
	-Wl,--strip-all \
	hhs_wasm.cpp -o hhs_threads.wasm

clean:
	rm -f nbody.wasm bh.wasm bh_shared.wasm hhs.wasm hhs_threads.wasm
