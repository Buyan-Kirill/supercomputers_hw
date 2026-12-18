#ifndef CG_IMPL_H
#define CG_IMPL_H

#include "cg.h"
#include "timing.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

struct StepSums
{
    double step;
    double residual;
};

inline void check_cg_input(const DiscreteProblem &problem, std::size_t size,
                           const SolverOptions &options)
{
    if (size != problem.local_block().storage_size()) {
        throw std::invalid_argument("Solution size must match the local block");
    }
    if (!std::isfinite(options.step_tolerance) || options.step_tolerance <= 0.
        || options.max_iterations == 0) {
        throw std::invalid_argument("Solver tolerance and iteration limit must be positive");
    }
}

template<class Ops, class Vector>
SolverResult solve_cg_impl(const Grid &grid, Ops &ops, Vector &solution,
                           const SolverOptions &options)
{
    std::size_t unknown_count = static_cast<std::size_t>(grid.x_intervals() - 1)
                              * (grid.y_intervals() - 1);
    std::size_t max_iterations = std::min(options.max_iterations, unknown_count);
    auto residual = ops.buffer();
    auto preconditioned = ops.buffer();
    auto direction = ops.buffer();
    auto operator_result = ops.buffer();
    auto trial_solution = ops.buffer();

    auto compute_residual = [&]() {
        ops.apply_operator(solution, operator_result);
        ops.residual(operator_result, residual);
    };
    auto residual_norm = [&]() {
        return std::sqrt(ops.dot(residual, residual));
    };
    auto restart_direction = [&]() {
        ops.precondition(residual, preconditioned);
        ops.copy_direction(preconditioned, direction);
        return ops.dot(residual, preconditioned);
    };
    auto positive = [](double value) { return std::isfinite(value) && value > 0.; };

    compute_residual();
    SolverResult result{0, 0., residual_norm(), SolverStatus::iteration_limit,
                        0, ops.functional(solution, residual), 0.};
    if (!std::isfinite(result.residual_norm) || !std::isfinite(result.functional_value)) {
        result.status = SolverStatus::numerical_breakdown;
        return result;
    }
    if (result.residual_norm == 0.) {
        result.status = SolverStatus::zero_residual;
        return result;
    }

    double residual_product = restart_direction();
    if (!positive(residual_product)) {
        result.status = SolverStatus::numerical_breakdown;
        return result;
    }

    auto loop_start = timing::Clock::now();
    for (std::size_t iteration = 1; iteration <= max_iterations; iteration++) {
        ops.apply_operator(direction, operator_result);
        double direction_product = ops.dot(direction, operator_result);
        if (!positive(direction_product)) {
            result.status = SolverStatus::numerical_breakdown;
            break;
        }
        double alpha = residual_product / direction_product;
        StepSums sums = ops.trial_step(solution, direction, operator_result, alpha,
                                      trial_solution, residual);
        result.iterations = iteration;
        double step_norm = std::sqrt(grid.x_step() * grid.y_step() * sums.step);
        double trial_functional = ops.functional(trial_solution, residual);
        if (!std::isfinite(step_norm) || !std::isfinite(sums.residual)
            || !std::isfinite(trial_functional)) {
            result.status = SolverStatus::numerical_breakdown;
            break;
        }

        double roundoff = 64. * std::numeric_limits<double>::epsilon()
                        * std::max(1., std::abs(result.functional_value));
        if (trial_functional > result.functional_value + roundoff) {
            result.restarts++;
            compute_residual();
            result.functional_value = ops.functional(solution, residual);
            if (residual_norm() == 0.) {
                result.status = SolverStatus::zero_residual;
                break;
            }
            residual_product = restart_direction();
            if (!positive(residual_product)) {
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
        if (sums.residual == 0.) {
            result.status = SolverStatus::zero_residual;
            break;
        }
        if (iteration == max_iterations) {
            break;
        }

        ops.precondition(residual, preconditioned);
        double next_residual_product = ops.dot(residual, preconditioned);
        if (!positive(next_residual_product)) {
            result.status = SolverStatus::numerical_breakdown;
            break;
        }
        double beta = next_residual_product / residual_product;
        ops.update_direction(preconditioned, beta, direction);
        residual_product = next_residual_product;
    }
    result.loop_seconds = timing::elapsed(loop_start);

    compute_residual();
    result.residual_norm = residual_norm();
    result.functional_value = ops.functional(solution, residual);
    if (!std::isfinite(result.residual_norm) || !std::isfinite(result.functional_value)) {
        result.status = SolverStatus::numerical_breakdown;
    }
    return result;
}

#endif
