CXX = g++
CXXFLAGS = -O3 -DNDEBUG -std=c++11 -Wall -Wextra -Wpedantic
CPPFLAGS = -Iinclude
SOURCES = $(wildcard src/*.cpp)
HEADERS = $(wildcard include/*.h)

.PHONY: all original

all: original

original: build/original/poisson

build/original/poisson: $(SOURCES) $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) -o $@
