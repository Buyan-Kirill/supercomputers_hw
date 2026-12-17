#ifndef GRID_H
#define GRID_H

#include "geometry.h"

#include <cstddef>

struct Block
{
    int first_i;
    int first_j;
    int nx;
    int ny;

    std::size_t stride() const { return static_cast<std::size_t>(nx) + 2; }
    std::size_t index(int i, int j) const { return j * stride() + i; }
    std::size_t storage_size() const { return stride() * (static_cast<std::size_t>(ny) + 2); }
};

class Grid
{
public:
    Grid(const Rectangle &bounds, int M, int N);

    int x_intervals() const;
    int y_intervals() const;
    double x_step() const;
    double y_step() const;

    double x(int i) const;
    double y(int j) const;
    std::size_t index(int i, int j) const;
    std::size_t node_count() const;
    Rectangle cell(int i, int j) const;
    Block interior_block() const { return {1, 1, M - 1, N - 1}; }

private:
    Rectangle bounds;
    int M;
    int N;
    double h1;
    double h2;
};

#endif
