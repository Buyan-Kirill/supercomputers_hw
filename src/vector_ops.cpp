#include "vector_ops.h"

#include <cmath>

double dot_product(const Grid &grid, const std::vector<double> &x, const std::vector<double> &y)
{
    double sum = 0.;
    int M = grid.x_intervals();
    int N = grid.y_intervals();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:sum)
#endif
    for (int j = 1; j < N; j++) {
        for (int i = 1; i < M; i++) {
            std::size_t node = grid.index(i, j);
            sum += x[node] * y[node];
        }
    }
    return grid.x_step() * grid.y_step() * sum;
}

double norm(const Grid &grid, const std::vector<double> &values)
{
    return std::sqrt(dot_product(grid, values, values));
}
