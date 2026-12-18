#include "problem.h"
#include "timing.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

double boundary_value(double x, double y)
{
    return std::sin(x + y);
}

#ifdef USE_MPI
DiscreteProblem::DiscreteProblem(const Grid &grid, const Ellipse &ellipse, MPI_Comm cart)
    : grid(grid), block(cart == MPI_COMM_NULL ? grid.interior_block() : cartesian_block(grid, cart)),
      cart(cart)
#else
DiscreteProblem::DiscreteProblem(const Grid &grid, const Ellipse &ellipse)
    : grid(grid), block(grid.interior_block())
#endif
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

    diagonal_values.resize(block.storage_size());
    rhs.resize(block.storage_size());
#ifdef USE_MPI
    if (cart != MPI_COMM_NULL) {
        MPI_Cart_shift(cart, 0, 1, &left, &right);
        MPI_Cart_shift(cart, 1, 1, &bottom, &top);
        if (left != MPI_PROC_NULL || right != MPI_PROC_NULL) {
            send_column.resize(block.ny);
            receive_column.resize(block.ny);
        }
    }
#endif

    timing::Timer timer(timing::assembly);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 1; j <= block.ny; j++) {
        for (int i = 1; i <= block.nx; i++) {
            int gi = block.first_i + (i - 1);
            int gj = block.first_j + (j - 1);
            std::size_t node = block.index(i, j);
            Rectangle cell = grid.cell(gi, gj);
            double fraction = ellipse.intersection_area(cell) / cell.area();
            double potential = (1. - fraction) * penalty;

            diagonal_values[node] = 2. * x_weight + 2. * y_weight + potential;
            rhs[node] = fraction + potential * boundary_value(grid.x(gi), grid.y(gj));
            if (gi == 1) {
                rhs[node] += x_weight * boundary_value(grid.x(0), grid.y(gj));
            }
            if (gi == M - 1) {
                rhs[node] += x_weight * boundary_value(grid.x(M), grid.y(gj));
            }
            if (gj == 1) {
                rhs[node] += y_weight * boundary_value(grid.x(gi), grid.y(0));
            }
            if (gj == N - 1) {
                rhs[node] += y_weight * boundary_value(grid.x(gi), grid.y(N));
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
    for (std::size_t i = 0; i < block.stride(); i++) {
        values[i] = 0.;
        values[block.index(0, block.ny + 1) + i] = 0.;
    }
    for (int j = 1; j <= block.ny; j++) {
        values[block.index(0, j)] = 0.;
        values[block.index(block.nx + 1, j)] = 0.;
    }
}

#ifdef USE_MPI
void DiscreteProblem::exchange_boundary(std::vector<double> &values) const
{
    timing::Timer timer(timing::halo);
    auto exchange_row = [&](int send_j, int destination, int receive_j, int source, int tag) {
        double *receive = values.data() + block.index(1, receive_j);
        if (source == MPI_PROC_NULL) {
            std::fill_n(receive, block.nx, 0.);
        }
        if (destination != MPI_PROC_NULL || source != MPI_PROC_NULL) {
            MPI_Sendrecv(values.data() + block.index(1, send_j), block.nx, MPI_DOUBLE,
                         destination, tag, receive, block.nx, MPI_DOUBLE, source, tag,
                         cart, MPI_STATUS_IGNORE);
        }
    };
    exchange_row(1, bottom, block.ny + 1, top, 0);
    exchange_row(block.ny, top, 0, bottom, 1);

    auto exchange_column = [&](int send_i, int destination, int receive_i, int source, int tag) {
        if (destination != MPI_PROC_NULL) {
            for (int j = 1; j <= block.ny; j++) {
                send_column[j - 1] = values[block.index(send_i, j)];
            }
        }
        if (destination != MPI_PROC_NULL || source != MPI_PROC_NULL) {
            MPI_Sendrecv(send_column.data(), block.ny, MPI_DOUBLE, destination, tag,
                         receive_column.data(), block.ny, MPI_DOUBLE, source, tag,
                         cart, MPI_STATUS_IGNORE);
        }
        for (int j = 1; j <= block.ny; j++) {
            values[block.index(receive_i, j)] =
                source == MPI_PROC_NULL ? 0. : receive_column[j - 1];
        }
    };
    exchange_column(1, left, block.nx + 1, right, 2);
    exchange_column(block.nx, right, 0, left, 3);
}
#endif

void DiscreteProblem::apply_operator(std::vector<double> &values,
                                     std::vector<double> &result) const
{
    std::size_t row_size = block.stride();
#ifdef USE_MPI
    if (cart != MPI_COMM_NULL) {
        exchange_boundary(values);
    }
#endif
    zero_boundary(result);
    timing::Timer timer(timing::stencil);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 1; j <= block.ny; j++) {
        for (int i = 1; i <= block.nx; i++) {
            std::size_t node = block.index(i, j);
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
    timing::Timer timer(timing::jacobi);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 1; j <= block.ny; j++) {
        for (int i = 1; i <= block.nx; i++) {
            std::size_t node = block.index(i, j);
            result[node] = residual[node] / diagonal_values[node];
        }
    }
}
