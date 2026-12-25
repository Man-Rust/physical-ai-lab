CXX := g++
CXXFLAGS := -O3 -march=native -std=c++20 -Wall -Wextra

all: inference_engine

inference_engine: 02_inference_engine.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: inference_engine
	./inference_engine

clean:
	rm -f inference_engine
