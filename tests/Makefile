# Native tests of the integrators (double precision): make && ./hhs_tests
# (g++: the clang install used for WebAssembly has no hosted C/C++ headers.
#  -O3 -fno-math-errno -fno-trapping-math: GCC vectorizes sqrt only without errno, if-converts selects
#  around divisions only without trapping math (clang, used for WebAssembly, defaults to both), and -O2
#  vectorizes little.)
all: hhs_tests sweep tree_check suns_ref

hhs_tests: hhs_tests.cpp ../src/integrator/hhs.hpp ../src/integrator/hhs_core.hpp ../src/integrator/tree.hpp
	g++ -O3 -fno-math-errno -fno-trapping-math -std=c++20 -Wall -Wno-unused-function hhs_tests.cpp -o hhs_tests

sweep: sweep.cpp ../src/integrator/hhs.hpp ../src/integrator/hhs_core.hpp ../src/integrator/tree.hpp
	g++ -O3 -fno-math-errno -fno-trapping-math -std=c++20 -Wall sweep.cpp -o sweep

tree_check: tree_check.cpp ../src/integrator/hhs.hpp ../src/integrator/hhs_core.hpp ../src/integrator/tree.hpp
	g++ -O3 -fno-math-errno -fno-trapping-math -std=c++20 -Wall -pthread tree_check.cpp -o tree_check

# Reference for test 8 (the galaxy's tide on the suns' orbit energy).
suns_ref: suns_ref.cpp
	g++ -O3 -fno-math-errno -std=c++20 -Wall suns_ref.cpp -o suns_ref

clean:
	rm -f hhs_tests sweep tree_check suns_ref
