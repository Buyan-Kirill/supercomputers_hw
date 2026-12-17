#include "cg.h"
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
              << "\nПример запуска:\n  " << program << " 20 20\n";
#ifdef _OPENMP
    std::cout << "Число потоков задаётся через OMP_NUM_THREADS.\n";
#endif
    std::cout << R"(
Вывод:
  relative_residual — относительная невязка системы
  max_error         — максимальная ошибка относительно эталона внутри эллипса
  iterations        — число итераций
  seconds           — время построения сетки, сборки и решения системы в секундах
)";
}
}

int main(int argc, char *argv[])
{
    if (argc == 2 && std::string(argv[1]) == "--help") {
        print_help(argv[0]);
        return 0;
    }
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " M N\n";
        std::cerr << "Help: " << argv[0] << " --help\n";
        return 1;
    }
    try {
        int M = parse_intervals(argv[1]);
        int N = parse_intervals(argv[2]);
        auto start = std::chrono::steady_clock::now();
        Grid grid({-1.05, 1.05, -0.525, 0.525}, M, N);
        DiscreteProblem problem(grid, Ellipse(1., 0.5));
        std::vector<double> solution(grid.node_count(), 0.);
        SolverOptions options{1.e-10, static_cast<std::size_t>(M - 1) * (N - 1)};
        SolverResult result = solve_cg(problem, solution, options);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (result.status != SolverStatus::step_tolerance && result.status != SolverStatus::zero_residual) {
            std::cerr << "Solver did not converge after " << result.iterations << " iterations\n";
            return 1;
        }
        std::cout << std::setprecision(12)
                  << "relative_residual=" << result.residual_norm / norm(grid, problem.right_hand_side())
                  << "\nmax_error=" << max_error(grid, solution)
                  << "\niterations=" << result.iterations
                  << "\nseconds=" << seconds << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
