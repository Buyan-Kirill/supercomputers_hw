#ifndef PROBLEM_H
#define PROBLEM_H

#include "grid.h"
#ifdef USE_MPI
#include "mpi_grid.h"
#endif

#include <vector>

double boundary_value(double x, double y);

class DiscreteProblem
{
public:
#ifdef USE_MPI
    DiscreteProblem(const Grid &grid, const Ellipse &ellipse, MPI_Comm cart = MPI_COMM_NULL);
    MPI_Comm communicator() const { return cart; }
#else
    DiscreteProblem(const Grid &grid, const Ellipse &ellipse);
#endif

    const Grid &get_grid() const;
    const Block &local_block() const { return block; }
    const std::vector<double> &diagonal() const;
    const std::vector<double> &right_hand_side() const;
    double horizontal_weight() const { return x_weight; }
    double vertical_weight() const { return y_weight; }

    void apply_operator(std::vector<double> &values, std::vector<double> &result) const;
    void apply_preconditioner(const std::vector<double> &residual, std::vector<double> &result) const;

private:
    void zero_boundary(std::vector<double> &values) const;

    Grid grid;
    Block block;
    std::vector<double> diagonal_values;
    std::vector<double> rhs;
    double x_weight;
    double y_weight;
#ifdef USE_MPI
    void exchange_boundary(std::vector<double> &values) const;
    MPI_Comm cart;
    int left, right, bottom, top;
    mutable std::vector<double> send_column, receive_column;
#endif
};

#endif
