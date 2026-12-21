# Native tests of the integrators (double precision): make && ./hhs_tests
# (g++: the clang install used for WebAssembly has no hosted C/C++ headers.)
all: hhs_tests sweep

hhs_tests: hhs_tests.cpp ../src/integrator/hhs.hpp ../src/integrator/hhs_core.hpp ../src/integrator/tree.hpp
	g++ -O2 -std=c++20 -Wall -Wno-unused-function hhs_tests.cpp -o hhs_tests

sweep: sweep.cpp ../src/integrator/hhs.hpp ../src/integrator/hhs_core.hpp ../src/integrator/tree.hpp
	g++ -O2 -std=c++20 -Wall sweep.cpp -o sweep

clean:
	rm -f hhs_tests sweep
