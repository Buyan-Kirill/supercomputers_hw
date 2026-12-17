CXX = g++
MPICXX = mpicxx
CXXFLAGS = -O3 -DNDEBUG -std=c++11 -Wall -Wextra -Wpedantic
CPPFLAGS = -Iinclude
CUDA_HOME ?= /usr/local/cuda
CUDA_LIBDIR ?= $(CUDA_HOME)/lib64
NVCC ?= $(CUDA_HOME)/bin/nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
CUDA_BUILD = build/cuda/$(ARCH)
SOURCES = $(wildcard src/*.cpp)
HEADERS = $(wildcard include/*.h) src/cg_impl.h

.PHONY: all original openmp mpi hybrid cuda

all: original openmp

original: build/original/poisson

openmp: build/openmp/poisson

mpi: build/mpi/poisson

hybrid: build/hybrid/poisson

cuda: $(CUDA_BUILD)/poisson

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

$(CUDA_BUILD)/cg_cuda.o: src/cg_cuda.cu $(HEADERS) Makefile
	mkdir -p $(@D)
	$(NVCC) $(CPPFLAGS) -O3 -DNDEBUG -std=c++11 -DUSE_MPI -DUSE_CUDA \
	    -arch=$(ARCH) -ccbin=$(HOST_COMP) -c $< -o $@

$(CUDA_BUILD)/poisson: $(SOURCES) $(HEADERS) $(CUDA_BUILD)/cg_cuda.o Makefile
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI -DUSE_CUDA \
	    $(SOURCES) $(CUDA_BUILD)/cg_cuda.o -L$(CUDA_LIBDIR) -lcudart -o $@
