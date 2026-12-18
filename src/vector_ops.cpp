#include "vector_ops.h"
#include "problem.h"
#include "timing.h"

#include <cmath>

namespace
{
double local_dot_product(const Block &block, const std::vector<double> &x,
                         const std::vector<double> &y)
{
    timing::Timer timer(timing::dot);
    double sum = 0.;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:sum)
#endif
    for (int j = 1; j <= block.ny; j++) {
        for (int i = 1; i <= block.nx; i++) {
            std::size_t node = block.index(i, j);
            sum += x[node] * y[node];
        }
    }
    return sum;
}
}

double dot_product(const Grid &grid, const std::vector<double> &x, const std::vector<double> &y)
{
    return grid.x_step() * grid.y_step() * local_dot_product(grid.interior_block(), x, y);
}

double norm(const Grid &grid, const std::vector<double> &values)
{
    return std::sqrt(dot_product(grid, values, values));
}

double dot_product(const DiscreteProblem &problem, const std::vector<double> &x,
                   const std::vector<double> &y)
{
    double sum = local_dot_product(problem.local_block(), x, y);
#ifdef USE_MPI
    MPI_Comm cart = problem.communicator();
    if (cart != MPI_COMM_NULL) {
        timing::Timer timer(timing::collective);
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, cart);
    }
#endif
    const Grid &grid = problem.get_grid();
    return grid.x_step() * grid.y_step() * sum;
}

double norm(const DiscreteProblem &problem, const std::vector<double> &values)
{
    return std::sqrt(dot_product(problem, values, values));
}
