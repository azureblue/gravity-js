# Same toolchain setup as test-world/src/mesh/cpp: freestanding clang -> wasm32 + SIMD128.
all: nbody.wasm

nbody.wasm: nbody.cpp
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

clean:
	rm -f nbody.wasm
