#include "cg.h"
#include "vector_ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace
{
double functional_value(const DiscreteProblem &problem, const std::vector<double> &solution,
                         const std::vector<double> &residual)
{
    const Grid &grid = problem.get_grid();
    const std::vector<double> &rhs = problem.right_hand_side();
    long double sum = 0.;
    const Block &block = problem.local_block();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:sum)
#endif
    for (int j = 1; j <= block.ny; j++) {
        for (int i = 1; i <= block.nx; i++) {
            std::size_t node = block.index(i, j);
            sum += (static_cast<long double>(rhs[node]) + residual[node]) * solution[node];
        }
    }
#ifdef USE_MPI
    MPI_Comm cart = problem.communicator();
    if (cart != MPI_COMM_NULL) {
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_LONG_DOUBLE, MPI_SUM, cart);
    }
#endif
    return static_cast<double>(-0.5L * grid.x_step() * grid.y_step() * sum);
}
}

SolverResult solve_cg(const DiscreteProblem &problem, std::vector<double> &solution,
                      const SolverOptions &options)
{
    const Grid &grid = problem.get_grid();
    const Block &block = problem.local_block();
    if (solution.size() != block.storage_size()) {
        throw std::invalid_argument("Solution size must match the local block");
    }
    if (!std::isfinite(options.step_tolerance) || options.step_tolerance <= 0.
        || options.max_iterations == 0) {
        throw std::invalid_argument("Solver tolerance and iteration limit must be positive");
    }

    int M = grid.x_intervals();
    int N = grid.y_intervals();
    std::size_t unknown_count = static_cast<std::size_t>(M - 1) * (N - 1);
    std::size_t max_iterations = std::min(options.max_iterations, unknown_count);
    const std::vector<double> &rhs = problem.right_hand_side();
    std::vector<double> residual(block.storage_size(), 0.);
    std::vector<double> preconditioned_residual(block.storage_size(), 0.);
    std::vector<double> direction(block.storage_size(), 0.);
    std::vector<double> operator_result(block.storage_size(), 0.);
    std::vector<double> trial_solution(block.storage_size(), 0.);

    auto compute_residual = [&]() {
        problem.apply_operator(solution, operator_result);
        for (int j = 1; j <= block.ny; j++) {
            for (int i = 1; i <= block.nx; i++) {
                std::size_t node = block.index(i, j);
                residual[node] = rhs[node] - operator_result[node];
            }
        }
    };
    auto restart_direction = [&]() {
        problem.apply_preconditioner(residual, preconditioned_residual);
        direction = preconditioned_residual;
        return dot_product(problem, residual, preconditioned_residual);
    };

    compute_residual();
    SolverResult result{0, 0., norm(problem, residual), SolverStatus::iteration_limit,
                        0, functional_value(problem, solution, residual)};
    if (!std::isfinite(result.residual_norm) || !std::isfinite(result.functional_value)) {
        result.status = SolverStatus::numerical_breakdown;
        return result;
    }
    if (result.residual_norm == 0.) {
        result.status = SolverStatus::zero_residual;
        return result;
    }

    double residual_product = restart_direction();
    if (!std::isfinite(residual_product) || residual_product <= 0.) {
        result.status = SolverStatus::numerical_breakdown;
        return result;
    }

    for (std::size_t iteration = 1; iteration <= max_iterations; iteration++) {
        problem.apply_operator(direction, operator_result);
        double direction_product = dot_product(problem, direction, operator_result);
        if (!std::isfinite(direction_product) || direction_product <= 0.) {
            result.status = SolverStatus::numerical_breakdown;
            break;
        }
        double alpha = residual_product / direction_product;
        double step_squared = 0.;
        double residual_squared = 0.;

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:step_squared,residual_squared)
#endif
        for (int j = 1; j <= block.ny; j++) {
            for (int i = 1; i <= block.nx; i++) {
                std::size_t node = block.index(i, j);
                trial_solution[node] = solution[node] + alpha * direction[node];
                residual[node] -= alpha * operator_result[node];
                double difference = trial_solution[node] - solution[node];
                step_squared += difference * difference;
                residual_squared += residual[node] * residual[node];
            }
        }

#ifdef USE_MPI
        MPI_Comm cart = problem.communicator();
        if (cart != MPI_COMM_NULL) {
            double sums[2] = {step_squared, residual_squared};
            MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, cart);
            step_squared = sums[0];
            residual_squared = sums[1];
        }
#endif
        result.iterations = iteration;
        double step_norm = std::sqrt(grid.x_step() * grid.y_step() * step_squared);
        double trial_functional = functional_value(problem, trial_solution, residual);
        if (!std::isfinite(step_norm) || !std::isfinite(residual_squared)
            || !std::isfinite(trial_functional)) {
            result.status = SolverStatus::numerical_breakdown;
            break;
        }

        double roundoff = 64. * std::numeric_limits<double>::epsilon()
                        * std::max(1., std::abs(result.functional_value));
        if (trial_functional > result.functional_value + roundoff) {
            result.restarts++;
            compute_residual();
            result.functional_value = functional_value(problem, solution, residual);
            if (norm(problem, residual) == 0.) {
                result.status = SolverStatus::zero_residual;
                break;
            }
            residual_product = restart_direction();
            if (!std::isfinite(residual_product) || residual_product <= 0.) {
                result.status = SolverStatus::numerical_breakdown;
                break;
            }
            continue;
        }

        solution.swap(trial_solution);
        result.functional_value = trial_functional;
        result.step_norm = step_norm;
        if (result.step_norm < options.step_tolerance) {
            result.status = SolverStatus::step_tolerance;
            break;
        }
        if (residual_squared == 0.) {
            result.status = SolverStatus::zero_residual;
            break;
        }
        if (iteration == max_iterations) {
            break;
        }

        problem.apply_preconditioner(residual, preconditioned_residual);
        double next_residual_product = dot_product(problem, residual, preconditioned_residual);
        if (!std::isfinite(next_residual_product) || next_residual_product <= 0.) {
            result.status = SolverStatus::numerical_breakdown;
            break;
        }
        double beta = next_residual_product / residual_product;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int j = 1; j <= block.ny; j++) {
            for (int i = 1; i <= block.nx; i++) {
                std::size_t node = block.index(i, j);
                direction[node] = preconditioned_residual[node] + beta * direction[node];
            }
        }
        residual_product = next_residual_product;
    }

    compute_residual();
    result.residual_norm = norm(problem, residual);
    result.functional_value = functional_value(problem, solution, residual);
    if (!std::isfinite(result.residual_norm) || !std::isfinite(result.functional_value)) {
        result.status = SolverStatus::numerical_breakdown;
    }
    return result;
}
