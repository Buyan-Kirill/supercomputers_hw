#ifndef VECTOR_OPS_H
#define VECTOR_OPS_H

#include "grid.h"

#include <vector>

double dot_product(const Grid &grid, const std::vector<double> &x, const std::vector<double> &y);
double norm(const Grid &grid, const std::vector<double> &values);

#endif
