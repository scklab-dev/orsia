#include "propagation.h"
#include "solar.h"

namespace orsia::radiative {
static auto absorption(const py::tuple& entries, Index width, const std::array<Index, 3>& shape) {
    const Index layers = shape[0], gases = shape[1], points = shape[2];
    return dispatch(entries, [&](auto scalar) {
        using T = decltype(scalar);
        const auto b = inputs<T, 2>(entries, width, {Field{{layers, gases}}, Field{{layers, gases, points}}});
        return spectrum<T>(points, layers, width, false, evaluate_points([&](auto real, auto out, Index p, Index k) {
            using Real = decltype(real);
            for (Index l = 0; l < layers; ++l) {
                Real depth{};
                for (Index g = 0; g < gases; ++g) {
                    const Index i = l * gases + g;
                    depth += b[0].template read<Real>(i, k) * b[1].template read<Real>(i * points + p, k);
                }
                out.write(l, p, k, depth);
            }
        }));
    });
}

static auto column_transmission(const py::tuple& entries, Index width, Index layers, Index points,
                                double mu) {
    return dispatch(entries, [&](auto scalar) {
        using T = decltype(scalar);
        const T cosine = checked_mu<T>(mu);
        const auto b = inputs<T, 1>(entries, width, {Field{{layers, points}}});
        return spectrum<T>(points, 1, width, true, evaluate_points([&](auto real, auto out, Index p, Index k) {
            using Real = decltype(real);
            using std::exp;
            Real depth{};
            for (Index l = 0; l < layers; ++l) depth += b[0].template read<Real>(l*points+p, k);
            out.write(0, p, k, exp(-depth / cosine));
        }));
    });
}

}

PYBIND11_MODULE(_transfer, m, pybind11::mod_gil_not_used()) {
    using namespace orsia::radiative;
    m.def("schwarzschild", &schwarzschild);
    m.def("thermal_column", &thermal_column);
    m.def("solar_column", &solar_column);
    m.def("absorption", &absorption);
    m.def("column_transmission", &column_transmission);
}
