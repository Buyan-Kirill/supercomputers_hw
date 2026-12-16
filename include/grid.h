#ifndef GRID_H
#define GRID_H

#include "geometry.h"

#include <cstddef>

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

private:
    Rectangle bounds;
    int M;
    int N;
    double h1;
    double h2;
};

#endif
