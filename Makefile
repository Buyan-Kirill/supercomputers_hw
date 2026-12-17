CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -DNDEBUG -std=c++11 -Wall -Wextra -Wpedantic
CPPFLAGS = -Iinclude
SOURCES = $(wildcard src/*.cpp)
HEADERS = $(wildcard include/*.h)

.PHONY: all original openmp mpi hybrid

all: original openmp

original: build/original/poisson

openmp: build/openmp/poisson

mpi: build/mpi/poisson

hybrid: build/hybrid/poisson

build/original/poisson: $(SOURCES) $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) -o $@

build/openmp/poisson: $(SOURCES) $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $(SOURCES) -o $@

build/mpi/poisson: $(SOURCES) $(HEADERS) Makefile
	mkdir -p $(@D)
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI $(SOURCES) -o $@

build/hybrid/poisson: $(SOURCES) $(HEADERS) Makefile
	mkdir -p $(@D)
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI -fopenmp $(SOURCES) -o $@
