#ifndef GEOMETRY_H
#define GEOMETRY_H

struct Rectangle
{
    double x_left;
    double x_right;
    double y_bottom;
    double y_top;

    double area() const;
};

class Ellipse
{
public:
    Ellipse(double a, double b, double x0 = 0., double y0 = 0.);

    bool contains(double x, double y) const;

    Rectangle bounding_rectangle() const;

    double intersection_area(const Rectangle &rectangle) const;

private:
    double a;
    double b;
    double x0;
    double y0;
};

#endif
