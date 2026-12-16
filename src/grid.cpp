#include "grid.h"

#include <cmath>
#include <stdexcept>

Grid::Grid(const Rectangle &bounds, int M, int N) : bounds(bounds), M(M), N(N)
{
    if (M <= 0 || N <= 0) {
        throw std::invalid_argument("Grid interval counts must be positive");
    }
    if (!std::isfinite(bounds.x_left) || !std::isfinite(bounds.x_right)
        || !std::isfinite(bounds.y_bottom) || !std::isfinite(bounds.y_top)
        || bounds.x_left >= bounds.x_right || bounds.y_bottom >= bounds.y_top) {
        throw std::invalid_argument("Grid bounds must be finite and strictly ordered");
    }

    h1 = (bounds.x_right - bounds.x_left) / M;
    h2 = (bounds.y_top - bounds.y_bottom) / N;
}

int Grid::x_intervals() const
{
    return M;
}

int Grid::y_intervals() const
{
    return N;
}

double Grid::x_step() const
{
    return h1;
}

double Grid::y_step() const
{
    return h2;
}

double Grid::x(int i) const
{
    return bounds.x_left + i * h1;
}

double Grid::y(int j) const
{
    return bounds.y_bottom + j * h2;
}

std::size_t Grid::index(int i, int j) const
{
    return static_cast<std::size_t>(j) * (static_cast<std::size_t>(M) + 1) + i;
}

std::size_t Grid::node_count() const
{
    return (static_cast<std::size_t>(M) + 1) * (static_cast<std::size_t>(N) + 1);
}

Rectangle Grid::cell(int i, int j) const
{
    double center_x = x(i);
    double center_y = y(j);
    return {center_x - h1 / 2., center_x + h1 / 2.,
            center_y - h2 / 2., center_y + h2 / 2.};
}
