#ifndef VECTOR_OPS_H
#define VECTOR_OPS_H

#include "grid.h"

#include <vector>

class DiscreteProblem;

double dot_product(const Grid &grid, const std::vector<double> &x, const std::vector<double> &y);
double norm(const Grid &grid, const std::vector<double> &values);
double dot_product(const DiscreteProblem &problem, const std::vector<double> &x,
                   const std::vector<double> &y);
double norm(const DiscreteProblem &problem, const std::vector<double> &values);

#endif
