#ifndef REFERENCE_H
#define REFERENCE_H

#include "grid.h"

#include <vector>

double max_error(const Grid &grid, const std::vector<double> &solution);
double max_error(const Grid &grid, const Block &block, const std::vector<double> &solution);

#endif
