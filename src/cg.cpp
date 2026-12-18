#include "cg_impl.h"
#include "timing.h"
#include "vector_ops.h"

namespace
{
using Vector = std::vector<double>;

struct CpuOps
{
    const DiscreteProblem &problem;
    const Block &block;

    Vector buffer() const { return Vector(block.storage_size()); }

    void apply_operator(Vector &values, Vector &result) const
    {
        problem.apply_operator(values, result);
    }

    void precondition(const Vector &r, Vector &z) const
    {
        problem.apply_preconditioner(r, z);
    }

    double dot(const Vector &a, const Vector &b) const
    {
        return dot_product(problem, a, b);
    }

    void copy_direction(const Vector &z, Vector &p) const
    {
        p = z;
    }

    void residual(const Vector &Ax, Vector &r) const
    {
        timing::Timer timer(timing::residual);
        const Vector &rhs = problem.right_hand_side();
        for (int j = 1; j <= block.ny; j++) {
            for (int i = 1; i <= block.nx; i++) {
                std::size_t node = block.index(i, j);
                r[node] = rhs[node] - Ax[node];
            }
        }
    }

    void update_direction(const Vector &z, double beta, Vector &p) const
    {
        timing::Timer timer(timing::direction);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int j = 1; j <= block.ny; j++) {
            for (int i = 1; i <= block.nx; i++) {
                std::size_t node = block.index(i, j);
                p[node] = z[node] + beta * p[node];
            }
        }
    }

    StepSums trial_step(const Vector &x, const Vector &p, const Vector &Ap, double alpha,
                        Vector &trial, Vector &r) const
    {
        double step_squared = 0.;
        double residual_squared = 0.;
        {
            timing::Timer timer(timing::trial);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) reduction(+:step_squared,residual_squared)
#endif
            for (int j = 1; j <= block.ny; j++) {
                for (int i = 1; i <= block.nx; i++) {
                    std::size_t node = block.index(i, j);
                    trial[node] = x[node] + alpha * p[node];
                    r[node] -= alpha * Ap[node];
                    double difference = trial[node] - x[node];
                    step_squared += difference * difference;
                    residual_squared += r[node] * r[node];
                }
            }
        }
        double sums[2] = {step_squared, residual_squared};
#ifdef USE_MPI
        MPI_Comm cart = problem.communicator();
        if (cart != MPI_COMM_NULL) {
            timing::Timer timer(timing::collective);
            MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, cart);
        }
#endif
        return {sums[0], sums[1]};
    }

    double functional(const Vector &x, const Vector &r) const
    {
        const Grid &grid = problem.get_grid();
        const Vector &rhs = problem.right_hand_side();
        long double sum = 0.;
        {
            timing::Timer timer(timing::functional);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) reduction(+:sum)
#endif
            for (int j = 1; j <= block.ny; j++) {
                for (int i = 1; i <= block.nx; i++) {
                    std::size_t node = block.index(i, j);
                    sum += (static_cast<long double>(rhs[node]) + r[node]) * x[node];
                }
            }
        }
#ifdef USE_MPI
        MPI_Comm cart = problem.communicator();
        if (cart != MPI_COMM_NULL) {
            timing::Timer timer(timing::collective);
            MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_LONG_DOUBLE, MPI_SUM, cart);
        }
#endif
        return static_cast<double>(-0.5L * grid.x_step() * grid.y_step() * sum);
    }
};
}

SolverResult solve_cg(const DiscreteProblem &problem, std::vector<double> &solution,
                      const SolverOptions &options)
{
    check_cg_input(problem, solution.size(), options);
    CpuOps ops{problem, problem.local_block()};
    return solve_cg_impl(problem.get_grid(), ops, solution, options);
}
