#include "cg.h"
#include "mpi_grid.h"
#include "reference.h"
#include "timing.h"
#include "vector_ops.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
int parse_count(const std::string &text, int minimum, const char *name)
{
    std::size_t end;
    int count = std::stoi(text, &end);
    if (end != text.size() || count < minimum) {
        throw std::invalid_argument(std::string(name) + " must be an integer of at least "
                                    + std::to_string(minimum));
    }
    return count;
}

void print_help(const char *program)
{
    std::cout << "Использование: " << program << " M N [max_iterations]\n"
              << "\nM и N — числа интервалов по x и y, оба не меньше 2.\n"
              << "\nПример запуска:\n  ";
#ifdef _OPENMP
    std::cout << "OMP_NUM_THREADS=4 ";
#endif
#if defined(USE_CUDA)
    std::cout << "mpirun -np 1 ";
#elif defined(USE_MPI)
    std::cout << "mpirun -np 2 ";
#endif
    std::cout << program << " 20 20\n";
    std::cout << R"(
max_iterations — необязательный предел числа итераций.
POISSON_TIMING=1 — вывести время по этапам в stderr.

Вывод:
  relative_residual — относительная невязка системы
  max_error         — максимальная ошибка относительно эталона внутри эллипса
  iterations        — число итераций
  seconds           — время построения сетки, сборки и решения системы в секундах
)";
}

int run(int argc, char *argv[], int rank
#ifdef USE_MPI
        , MPI_Comm &cart
#endif
)
{
    if (argc == 2 && std::string(argv[1]) == "--help") {
        if (rank == 0) {
            print_help(argv[0]);
        }
        return 0;
    }
    if (argc != 3 && argc != 4) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " M N [max_iterations]\n";
            std::cerr << "Help: " << argv[0] << " --help\n";
        }
        return 1;
    }
    int M = parse_count(argv[1], 2, "M");
    int N = parse_count(argv[2], 2, "N");
    std::size_t iteration_limit = argc == 4 ? parse_count(argv[3], 1, "max_iterations") : 0;
#ifdef USE_MPI
    {
        timing::Timer timer(timing::collective);
        MPI_Barrier(MPI_COMM_WORLD);
    }
#endif
    timing::Timer cleanup(timing::cleanup, false);
    auto start = timing::Clock::now();
    Grid grid({-1.05, 1.05, -0.525, 0.525}, M, N);
    std::size_t unknowns = static_cast<std::size_t>(M - 1) * (N - 1);
    if (iteration_limit > unknowns) {
        throw std::invalid_argument("max_iterations exceeds the number of grid unknowns");
    }
#ifdef USE_MPI
    cart = create_cartesian_grid(grid);
    if (cart == MPI_COMM_NULL) {
        if (rank == 0) {
            std::cerr << "No valid partition for this grid and MPI process count\n";
        }
        return 1;
    }
    DiscreteProblem problem(grid, Ellipse(1., 0.5), cart);
#else
    DiscreteProblem problem(grid, Ellipse(1., 0.5));
#endif
    const Block &block = problem.local_block();
    std::vector<double> solution(block.storage_size(), 0.);
    SolverOptions options{1.e-10, iteration_limit ? iteration_limit : unknowns};
    if (timing::enabled()) {
        timing::times()[timing::setup] = timing::elapsed(start);
    }
#ifdef USE_CUDA
    SolverResult result = solve_cg_cuda(problem, solution, options);
#else
    SolverResult result = solve_cg(problem, solution, options);
#endif
    double seconds = timing::elapsed(start);
    bool converged = result.status == SolverStatus::step_tolerance || result.status == SolverStatus::zero_residual;
    bool reached_limit = iteration_limit && result.status == SolverStatus::iteration_limit;
    if (!converged && !reached_limit) {
        if (rank == 0) {
            std::cerr << "Solver did not converge after " << result.iterations << " iterations\n";
        }
        return 1;
    }

    double relative_residual = result.residual_norm / norm(problem, problem.right_hand_side());
    double error;
    {
        timing::Timer timer(timing::reference);
        error = max_error(grid, block, solution);
    }
#ifdef USE_MPI
    const double local_metrics[3] = {seconds, error, result.loop_seconds};
    double global_metrics[3] = {};
    {
        timing::Timer timer(timing::collective);
        MPI_Reduce(local_metrics, global_metrics, 3, MPI_DOUBLE, MPI_MAX, 0, cart);
    }
    if (rank == 0) {
        seconds = global_metrics[0];
        error = global_metrics[1];
        result.loop_seconds = global_metrics[2];
    }
#endif
    if (rank == 0) {
        std::cout << std::setprecision(12)
                  << "relative_residual=" << relative_residual
                  << "\nmax_error=" << error
                  << "\niterations=" << result.iterations
                  << "\nseconds=" << seconds << '\n';
        if (iteration_limit) {
            std::cout << "solver_status=" << (converged ? "converged" : "iteration_limit") << '\n';
            std::cout << "cg_loop_seconds=" << result.loop_seconds << '\n'
                      << "restarts=" << result.restarts << '\n';
        } else if (timing::enabled()) {
            std::cerr << "timing restarts=" << result.restarts << '\n';
        }
    }
    cleanup.begin();
    return 0;
}
}

int main(int argc, char *argv[])
{
    auto start = timing::Clock::now();
    int rank = 0;
#ifdef USE_MPI
#ifdef _OPENMP
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        std::cerr << "MPI_Init_thread failed\n";
        return 1;
    }
    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "MPI does not support MPI_THREAD_FUNNELED\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
#else
    MPI_Init(&argc, &argv);
#endif
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm cart = MPI_COMM_NULL;
#endif
    if (timing::enabled()) {
        timing::times()[timing::init] = timing::elapsed(start);
    }
    try {
#ifdef USE_MPI
        int status = run(argc, argv, rank, cart);
        {
            timing::Timer timer(timing::finalize);
            if (cart != MPI_COMM_NULL) {
                MPI_Comm_free(&cart);
            }
            MPI_Finalize();
        }
#else
        int status = run(argc, argv, rank);
#endif
        if (timing::enabled() && (argc == 3 || argc == 4)) {
            std::cerr << timing::summary(rank, start);
        }
        return status;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
}
