#include "mpi_grid.h"

#ifdef USE_MPI
#include <algorithm>
#include <limits>

namespace
{
bool has_interior_nodes(int intervals, int parts)
{
    return intervals >= parts && intervals / parts + (intervals % parts != 0) >= 2;
}

int split_point(int intervals, int parts, int coord)
{
    return coord * (intervals / parts) + std::min(coord, intervals % parts);
}
}

MPI_Comm create_cartesian_grid(const Grid &grid)
{
    int processes;
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    const int M = grid.x_intervals();
    const int N = grid.y_intervals();
    int dims[2] = {0, 0};
    long long shortest_interfaces = std::numeric_limits<long long>::max();

    for (int px = 1; px <= std::min(processes, M); px++) {
        if (processes % px != 0) {
            continue;
        }
        const int py = processes / px;
        if (!has_interior_nodes(M, px) || !has_interior_nodes(N, py)) {
            continue;
        }

        const long long min_x = M / px + 1LL;
        const long long min_y = N / py + 1LL;
        const long long max_x = min_x + (M % px != 0);
        const long long max_y = min_y + (N % py != 0);
        if (max_x > 2 * min_y || max_y > 2 * min_x) {
            continue;
        }

        const long long interfaces = (px - 1LL) * (N - 1) + (py - 1LL) * (M - 1);
        if (interfaces < shortest_interfaces) {
            dims[0] = px;
            dims[1] = py;
            shortest_interfaces = interfaces;
        }
    }

    if (dims[0] == 0) {
        return MPI_COMM_NULL;
    }
    int periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    return cart;
}

Block cartesian_block(const Grid &grid, MPI_Comm cart)
{
    int dims[2], periods[2], coords[2];
    MPI_Cart_get(cart, 2, dims, periods, coords);
    const int M = grid.x_intervals();
    const int N = grid.y_intervals();
    const int first_i = std::max(1, split_point(M, dims[0], coords[0]));
    const int first_j = std::max(1, split_point(N, dims[1], coords[1]));
    const int end_i = split_point(M, dims[0], coords[0] + 1);
    const int end_j = split_point(N, dims[1], coords[1] + 1);
    return {first_i, first_j, end_i - first_i, end_j - first_j};
}
#endif
