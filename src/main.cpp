#include "cg.h"
#include "mpi_grid.h"
#include "reference.h"
#include "vector_ops.h"

#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
int parse_intervals(const std::string &text)
{
    std::size_t end;
    int intervals = std::stoi(text, &end);
    if (end != text.size() || intervals < 2) {
        throw std::invalid_argument("Grid interval counts must be integers of at least 2");
    }
    return intervals;
}

void print_help(const char *program)
{
    std::cout << "Использование: " << program << " M N\n"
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
    if (argc != 3) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " M N\n";
            std::cerr << "Help: " << argv[0] << " --help\n";
        }
        return 1;
    }

    int M = parse_intervals(argv[1]);
    int N = parse_intervals(argv[2]);
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    auto start = std::chrono::steady_clock::now();
    Grid grid({-1.05, 1.05, -0.525, 0.525}, M, N);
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
    SolverOptions options{1.e-10, static_cast<std::size_t>(M - 1) * (N - 1)};
#ifdef USE_CUDA
    SolverResult result = solve_cg_cuda(problem, solution, options);
#else
    SolverResult result = solve_cg(problem, solution, options);
#endif
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (result.status != SolverStatus::step_tolerance && result.status != SolverStatus::zero_residual) {
        if (rank == 0) {
            std::cerr << "Solver did not converge after " << result.iterations << " iterations\n";
        }
        return 1;
    }

    double relative_residual = result.residual_norm / norm(problem, problem.right_hand_side());
    double error = max_error(grid, block, solution);
#ifdef USE_MPI
    const double local_metrics[2] = {seconds, error};
    double global_metrics[2] = {};
    MPI_Reduce(local_metrics, global_metrics, 2, MPI_DOUBLE, MPI_MAX, 0, cart);
    if (rank == 0) {
        seconds = global_metrics[0];
        error = global_metrics[1];
    }
#endif
    if (rank == 0) {
        std::cout << std::setprecision(12)
                  << "relative_residual=" << relative_residual
                  << "\nmax_error=" << error
                  << "\niterations=" << result.iterations
                  << "\nseconds=" << seconds << '\n';
    }
    return 0;
}
}

int main(int argc, char *argv[])
{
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
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm cart = MPI_COMM_NULL;
#endif
    try {
#ifdef USE_MPI
        int status = run(argc, argv, rank, cart);
        if (cart != MPI_COMM_NULL) {
            MPI_Comm_free(&cart);
        }
        MPI_Finalize();
        return status;
#else
        return run(argc, argv, 0);
#endif
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
}
