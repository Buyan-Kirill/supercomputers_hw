#include "reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

double max_error(const Grid &grid, const Block &block, const std::vector<double> &solution)
{
    const int degree = 20;
    const int samples = 1024;
    const double pi = std::acos(-1.);
    const double c = std::sqrt(0.75);
    const double mu = std::atanh(0.5);
    std::array<double, degree + 1> cosine{}, sine{};

    for (int k = 0; k < samples; k++) {
        double angle = 2. * pi * k / samples;
        double value = std::sin(std::cos(angle) + 0.5 * std::sin(angle)) / samples;
        for (int n = 0; n <= degree; n++) {
            cosine[n] += value * std::cos(n * angle);
            sine[n] += value * std::sin(n * angle);
        }
    }
    for (int n = 1; n <= degree; n++) {
        cosine[n] *= 2. / std::cosh(n * mu);
        sine[n] *= 2. / std::sinh(n * mu);
    }

    double error = 0.;
    for (int j = 1; j <= block.ny; j++) {
        for (int i = 1; i <= block.nx; i++) {
            double x = grid.x(block.first_i + (i - 1));
            double y = grid.y(block.first_j + (j - 1));
            if (x * x + 4. * y * y >= 1.) {
                continue;
            }
            std::complex<double> z(x / c, y / c);
            std::complex<double> previous = 1., current = z;
            double value = (1. - x * x - 4. * y * y) / 10. + cosine[0];
            for (int n = 1; n <= degree; n++) {
                value += cosine[n] * current.real() + sine[n] * current.imag();
                std::complex<double> next = 2. * z * current - previous;
                previous = current;
                current = next;
            }
            error = std::max(error, std::abs(solution[block.index(i, j)] - value));
        }
    }
    return error;
}

double max_error(const Grid &grid, const std::vector<double> &solution)
{
    return max_error(grid, grid.interior_block(), solution);
}
