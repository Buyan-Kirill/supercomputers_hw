#include "geometry.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace
{
long double unit_disk_area_from_origin(long double width, long double height)
{
    if (width * width + height * height <= 1.) {
        return width * height;
    }

    const long double pi = std::acos(-1.L);
    return 0.5L * (width * std::sqrt((1.L - width) * (1.L + width))
                + height * std::sqrt((1.L - height) * (1.L + height))
                + std::asin(width) + std::asin(height) - pi / 2.L);
}

long double signed_unit_disk_area_from_origin(long double x, long double y)
{
    long double area = unit_disk_area_from_origin(std::abs(x), std::abs(y));
    return (x < 0.) != (y < 0.) ? -area : area;
}
}

double Rectangle::area() const
{
    return (x_right - x_left) * (y_top - y_bottom);
}

Ellipse::Ellipse(double a, double b, double x0, double y0)
    : a(a), b(b), x0(x0), y0(y0)
{
    if (!std::isfinite(a) || !std::isfinite(b) || a <= 0. || b <= 0.) {
        throw std::invalid_argument("Ellipse semiaxes must be finite and positive");
    }
    if (!std::isfinite(x0) || !std::isfinite(y0)) {
        throw std::invalid_argument("Ellipse center must be finite");
    }
}

bool Ellipse::contains(double x, double y) const
{
    double X = (x - x0) / a;
    double Y = (y - y0) / b;
    return X * X + Y * Y < 1.;
}

Rectangle Ellipse::bounding_rectangle() const
{
    return {x0 - a, x0 + a, y0 - b, y0 + b};
}

double Ellipse::intersection_area(const Rectangle &rectangle) const
{
    long double x_left = (static_cast<long double>(rectangle.x_left) - x0) / a;
    long double x_right = (static_cast<long double>(rectangle.x_right) - x0) / a;
    long double y_bottom = (static_cast<long double>(rectangle.y_bottom) - y0) / b;
    long double y_top = (static_cast<long double>(rectangle.y_top) - y0) / b;

    long double max_abs_x = std::max(std::abs(x_left), std::abs(x_right));
    long double max_abs_y = std::max(std::abs(y_bottom), std::abs(y_top));
    if (max_abs_x * max_abs_x + max_abs_y * max_abs_y <= 1.) {
        return rectangle.area();
    }

    x_left = std::max(x_left, -1.L);
    x_right = std::min(x_right, 1.L);
    y_bottom = std::max(y_bottom, -1.L);
    y_top = std::min(y_top, 1.L);
    if (x_left >= x_right || y_bottom >= y_top) {
        return 0.;
    }

    long double closest_x = std::max(x_left, std::min(0.L, x_right));
    long double closest_y = std::max(y_bottom, std::min(0.L, y_top));
    if (closest_x * closest_x + closest_y * closest_y >= 1.) {
        return 0.;
    }

    long double area = signed_unit_disk_area_from_origin(x_right, y_top)
                     - signed_unit_disk_area_from_origin(x_left, y_top)
                     - signed_unit_disk_area_from_origin(x_right, y_bottom)
                     + signed_unit_disk_area_from_origin(x_left, y_bottom);

    return static_cast<double>(static_cast<long double>(a) * b * area);
}
