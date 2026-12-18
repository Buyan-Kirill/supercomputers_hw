#ifndef CG_H
#define CG_H

#include "problem.h"

#include <cstddef>
#include <vector>

struct SolverOptions
{
    double step_tolerance;
    std::size_t max_iterations;
};

enum class SolverStatus
{
    step_tolerance,
    zero_residual,
    iteration_limit,
    numerical_breakdown
};

struct SolverResult
{
    std::size_t iterations;
    double step_norm;
    double residual_norm;
    SolverStatus status;
    std::size_t restarts;
    double functional_value;
    double loop_seconds;
};

SolverResult solve_cg(const DiscreteProblem &problem, std::vector<double> &solution,
                      const SolverOptions &options);

#ifdef USE_CUDA
SolverResult solve_cg_cuda(const DiscreteProblem &problem, std::vector<double> &solution,
                           const SolverOptions &options);
#endif

#endif
