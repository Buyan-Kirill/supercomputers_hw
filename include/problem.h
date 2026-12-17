#ifndef PROBLEM_H
#define PROBLEM_H

#include "grid.h"

#include <vector>

double boundary_value(double x, double y);

class DiscreteProblem
{
public:
    DiscreteProblem(const Grid &grid, const Ellipse &ellipse);

    const Grid &get_grid() const;
    const std::vector<double> &diagonal() const;
    const std::vector<double> &right_hand_side() const;

    void apply_operator(const std::vector<double> &values, std::vector<double> &result) const;
    void apply_preconditioner(const std::vector<double> &residual, std::vector<double> &result) const;

private:
    void zero_boundary(std::vector<double> &values) const;

    Grid grid;
    std::vector<double> diagonal_values;
    std::vector<double> rhs;
    double x_weight;
    double y_weight;
};

#endif
