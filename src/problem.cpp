#include "problem.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

double boundary_value(double x, double y)
{
    return std::sin(x + y);
}

DiscreteProblem::DiscreteProblem(const Grid &grid, const Ellipse &ellipse)
    : grid(grid), diagonal_values(grid.node_count(), 0.), rhs(grid.node_count(), 0.)
{
    int M = grid.x_intervals();
    int N = grid.y_intervals();
    if (M < 2 || N < 2) {
        throw std::invalid_argument("Discrete problem needs interior grid nodes");
    }

    Rectangle ellipse_bounds = ellipse.bounding_rectangle();
    if (grid.x(0) >= ellipse_bounds.x_left || grid.x(M) <= ellipse_bounds.x_right
        || grid.y(0) >= ellipse_bounds.y_bottom || grid.y(N) <= ellipse_bounds.y_top) {
        throw std::invalid_argument("Grid rectangle must strictly contain the ellipse");
    }

    double h1 = grid.x_step();
    double h2 = grid.y_step();
    x_weight = 1. / (h1 * h1);
    y_weight = 1. / (h2 * h2);
    double h = std::max(h1, h2);
    double epsilon = h * h;
    double penalty = 1. / (epsilon * epsilon);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 1; j < N; j++) {
        for (int i = 1; i < M; i++) {
            std::size_t node = grid.index(i, j);
            Rectangle cell = grid.cell(i, j);
            double fraction = ellipse.intersection_area(cell) / cell.area();
            double potential = (1. - fraction) * penalty;

            diagonal_values[node] = 2. * x_weight + 2. * y_weight + potential;
            rhs[node] = fraction + potential * boundary_value(grid.x(i), grid.y(j));
            if (i == 1) {
                rhs[node] += x_weight * boundary_value(grid.x(0), grid.y(j));
            }
            if (i == M - 1) {
                rhs[node] += x_weight * boundary_value(grid.x(M), grid.y(j));
            }
            if (j == 1) {
                rhs[node] += y_weight * boundary_value(grid.x(i), grid.y(0));
            }
            if (j == N - 1) {
                rhs[node] += y_weight * boundary_value(grid.x(i), grid.y(N));
            }
        }
    }
}

const Grid &DiscreteProblem::get_grid() const
{
    return grid;
}

const std::vector<double> &DiscreteProblem::diagonal() const
{
    return diagonal_values;
}

const std::vector<double> &DiscreteProblem::right_hand_side() const
{
    return rhs;
}

void DiscreteProblem::zero_boundary(std::vector<double> &values) const
{
    int M = grid.x_intervals();
    int N = grid.y_intervals();
    for (int j = 0; j <= N; j++) {
        values[grid.index(0, j)] = 0.;
        values[grid.index(M, j)] = 0.;
    }
    for (int i = 1; i < M; i++) {
        values[grid.index(i, 0)] = 0.;
        values[grid.index(i, N)] = 0.;
    }
}

void DiscreteProblem::apply_operator(const std::vector<double> &values,
                                     std::vector<double> &result) const
{
    int M = grid.x_intervals();
    int N = grid.y_intervals();
    std::size_t row_size = static_cast<std::size_t>(M) + 1;
    zero_boundary(result);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 1; j < N; j++) {
        for (int i = 1; i < M; i++) {
            std::size_t node = grid.index(i, j);
            result[node] = diagonal_values[node] * values[node]
                         - x_weight * (values[node - 1] + values[node + 1])
                         - y_weight * (values[node - row_size] + values[node + row_size]);
        }
    }
}

void DiscreteProblem::apply_preconditioner(const std::vector<double> &residual,
                                           std::vector<double> &result) const
{
    zero_boundary(result);
    int M = grid.x_intervals();
    int N = grid.y_intervals();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 1; j < N; j++) {
        for (int i = 1; i < M; i++) {
            std::size_t node = grid.index(i, j);
            result[node] = residual[node] / diagonal_values[node];
        }
    }
}
