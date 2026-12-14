#pragma once
#include <array>
#include <stdexcept>
#include <utility>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <orsia_foundations/forwarddiff.h>

namespace orsia::radiative {
namespace py = pybind11;
namespace fd = orsia_foundations::forwarddiff;
using Index = py::ssize_t;
template<class T> using Array = py::array_t<T, py::array::c_style>;
template<class Real> using Scalar = decltype(fd::primal(Real{}));
constexpr double pi = 3.14159265358979323846;

inline Index product(Index a, Index b) {
    constexpr Index limit = PY_SSIZE_T_MAX / sizeof(fd::Dual<double>);
    if (a < 0 || b < 0 || a > limit || b > limit || (b && a > limit / b))
        throw std::invalid_argument("transfer shape exceeds native bounds");
    return a * b;
}

template<class T>
py::buffer_info checked_buffer(py::handle object, const std::vector<Index>& shape) {
    if (!py::isinstance<Array<T>>(object))
        throw std::invalid_argument("native transfer needs contiguous buffers of the expected dtype");
    auto view = py::reinterpret_borrow<Array<T>>(object).request();
    if (reinterpret_cast<std::uintptr_t>(view.ptr) % alignof(T) != 0)
        throw std::invalid_argument("unaligned native transfer buffer");
    if (view.shape != shape) throw std::invalid_argument("native transfer buffer shape mismatch");
    return view;
}

inline py::buffer_info checked_rule(py::handle rule, Index columns) {
    if (!py::isinstance<Array<double>>(rule))
        throw std::invalid_argument("native quadrature needs a contiguous float64 array");
    const auto array = py::reinterpret_borrow<Array<double>>(rule);
    if (array.ndim() != 2) throw std::invalid_argument("native quadrature must be two-dimensional");
    product(array.shape(0), columns);
    return checked_buffer<double>(rule, {array.shape(0), columns});
}

template<class T> T checked_mu(double mu) {
    if (!(mu > 0 && mu <= 1) || T(mu) == T(0))
        throw std::invalid_argument("zenith cosine must be in (0, 1] in the transfer dtype");
    return T(mu);
}

struct Samples {
    py::buffer_info values, seeds;
    Index width{};

    template<class Real> Real read(Index i, Index direction) const {
        using T = Scalar<Real>;
        const T value = values.ptr ? static_cast<const T*>(values.ptr)[i] : T(0);
        if constexpr (std::is_floating_point_v<Real>) return value;
        else return {value, seeds.ptr ? static_cast<const T*>(seeds.ptr)[i * width + direction] : T(0)};
    }
};

struct Field {
    enum Kind { active, optional, fixed };
    std::vector<Index> shape;
    Kind kind = active;
};

inline py::tuple field_pair(py::handle entry) {
    if (!py::isinstance<py::tuple>(entry) || py::len(entry) != 2)
        throw std::invalid_argument("native transfer field must be a pair of values and directions");
    return py::reinterpret_borrow<py::tuple>(entry);
}

template<class Run> py::tuple dispatch(const py::tuple& entries, Run run) {
    if (entries.empty() || entries[0].is_none())
        throw std::invalid_argument("native transfer is missing a required field");
    const auto first = field_pair(entries[0]);
    if (py::isinstance<Array<float>>(first[0])) return run(float{});
    if (py::isinstance<Array<double>>(first[0])) return run(double{});
    throw std::invalid_argument("native transfer needs contiguous float32 or float64 buffers");
}

template<class T, std::size_t N>
auto inputs(const py::tuple& entries, Index width, const std::array<Field, N>& fields) {
    if (entries.size() != N || width < -1)
        throw std::invalid_argument("native transfer input count or width mismatch");
    std::array<Samples, N> samples;
    bool seeded = false;
    for (std::size_t j = 0; j < N; ++j) {
        const auto& spec = fields[j];
        if (entries[j].is_none()) {
            if (spec.kind != Field::optional) throw std::invalid_argument("native transfer is missing a required field");
            continue;
        }
        const auto field = field_pair(entries[j]);
        Index size = 1;
        for (auto axis : spec.shape) size = product(size, axis);
        samples[j].values = checked_buffer<T>(field[0], spec.shape);
        samples[j].width = width;
        if (!field[1].is_none()) {
            if (spec.kind == Field::fixed || width < 0) throw std::invalid_argument("unexpected native transfer directions");
            product(size, width);
            auto shape = spec.shape;
            shape.push_back(width);
            samples[j].seeds = checked_buffer<T>(field[1], shape);
            seeded = true;
        }
    }
    if (width >= 0 && !seeded) throw std::invalid_argument("native transfer width requires a direction buffer");
    return samples;
}

template<class T> struct SpectrumWriter {
    T* values;
    T* seeds;
    Index points, width;

    template<class Real> void write(Index band, Index point, Index direction, Real value) const {
        const Index i = band * points + point;
        if (direction == 0) values[i] = fd::primal(value);
        if constexpr (!std::is_floating_point_v<Real>) seeds[i * width + direction] = value.tangent;
    }
};

// Dispatch once over a spectrum, keeping native scratch outside the point loop.
template<class T, class Run>
py::tuple spectrum(Index points, Index bands, Index width, bool squeeze, Run run) {
    product(product(points, bands), std::max(width, Index(1)));
    if (squeeze && bands != 1) throw std::invalid_argument("invalid transfer output shape");
    std::vector<Index> shape = squeeze ? std::vector<Index>{points} : std::vector<Index>{bands, points};
    Array<T> values(shape), seeds;
    SpectrumWriter<T> out{values.mutable_data(), nullptr, points, width};
    if (width >= 0) {
        shape.push_back(width);
        seeds = Array<T>(shape);
        out.seeds = seeds.mutable_data();
    }
    {
        py::gil_scoped_release release;
        if (width > 0) run(fd::Dual<T>{}, out);
        else run(T{}, out);
    }
    return py::make_tuple(values, width < 0 ? py::object(py::none()) : py::object(seeds));
}

template<class Evaluate>
auto evaluate_points(Evaluate evaluate) {
    return [=](auto real, const auto& out) {
        using Real = decltype(real);
        for (Index k = 0; k < std::max(Index(1), out.width); ++k)
            for (Index p = 0; p < out.points; ++p)
                evaluate(Real{}, out, p, k);
    };
}
}
