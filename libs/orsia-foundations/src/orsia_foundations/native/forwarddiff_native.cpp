/* NumPy-buffer transport for the shared, Python-independent differentiation core.
 * Inputs are borrowed for this call and must remain stable. Outputs are fresh,
 * except *_into functions which require caller-owned nonoverlapping storage.
 * No cached Python objects, process-global scratch or worker threads are used.
 */
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <orsia_foundations/forwarddiff.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace py = pybind11;
namespace fd = orsia_foundations::forwarddiff;

// A borrowed strided tensor, with byte strides and an explicit scalar precision.
// The buffer owner is retained by the binding arguments throughout computation.
template<class T> struct TensorView {
    py::buffer_info info;
    bool contiguous;
    explicit TensorView(py::array array, bool writable = false)
        : info(array.request(writable)), contiguous(array.flags() & py::array::c_style) {
        // Use NumPy dtype equivalence, not object identity: dtype metadata does
        // not change the layout. A non-native byte order is not equivalent.
        if (!array.dtype().equal(py::dtype::of<T>()))
            throw py::value_error("native differentiation requires matching float32/float64 arrays");
    }
    py::ssize_t offset(py::ssize_t index) const {
        if (contiguous) return index * sizeof(T);
        if (info.ndim == 1) return index * info.strides[0];
        py::ssize_t result = 0;
        for (py::ssize_t axis = info.ndim; axis-- > 0;) {
            result += (index % info.shape[axis]) * info.strides[axis];
            index /= info.shape[axis];
        }
        return result;
    }
    py::ssize_t row_offset(py::ssize_t index) const {
        if (info.ndim == 2) return index * info.strides[0];
        return offset(index * info.shape.back());
    }
    T get(py::ssize_t index) const {
        T value;
        std::memcpy(&value, static_cast<const char*>(info.ptr) + offset(index), sizeof(T));
        return value;
    }
};

template<class T> T load_scalar(const char* address) {
    T value;
    std::memcpy(&value, address, sizeof(T));
    return value;
}

template<class T> void store_scalar(char* address, T value) {
    std::memcpy(address, &value, sizeof(T));
}

template<class T> py::ssize_t direction_count(const TensorView<T>& value, const TensorView<T>& seed) {
    auto shape = seed.info.shape;
    if (shape.empty()) throw py::value_error("a tangent requires a direction axis");
    const auto count = shape.back();
    shape.pop_back();
    if (shape != value.info.shape) throw py::value_error("native tangent shape mismatch");
    return count;
}

template<class T> void unary_into(fd::Unary operation, py::array input, py::array value,
                                  py::array seed, py::array output) {
    TensorView<T> x(input), y(value), dx(seed), out(output, true);
    const auto count = direction_count(x, dx);
    if (y.info.shape != x.info.shape || out.info.shape != dx.info.shape)
        throw py::value_error("native unary output shape mismatch");
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < x.info.size; ++i) {
        const T input_value = x.get(i), output_value = y.get(i);
        const T slope = fd::unary_slope(operation, input_value, output_value);
        if (!count) continue;
        const auto* seed = static_cast<const char*>(dx.info.ptr) + dx.row_offset(i);
        auto* target = static_cast<char*>(out.info.ptr) + out.row_offset(i);
        for (py::ssize_t d = 0; d < count; ++d) {
            const T differential = fd::unary_differential(operation, input_value, output_value,
                load_scalar<T>(seed + d*dx.info.strides.back()), slope);
            store_scalar(target + d*out.info.strides.back(), differential);
        }
    }
}

template<class T> void binary_into(fd::Binary operation, py::array left, py::array right,
                                   py::array left_seed, py::array right_seed, py::array output) {
    TensorView<T> a(left), b(right), da(left_seed), db(right_seed), out(output, true);
    const auto count = direction_count(a, da);
    if (b.info.shape != a.info.shape || db.info.shape != da.info.shape || out.info.shape != da.info.shape)
        throw py::value_error("native binary output shape mismatch");
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < a.info.size && count; ++i) {
        const T av = a.get(i), bv = b.get(i);
        const auto* left_row = static_cast<const char*>(da.info.ptr) + da.row_offset(i);
        const auto* right_row = static_cast<const char*>(db.info.ptr) + db.row_offset(i);
        auto* target = static_cast<char*>(out.info.ptr) + out.row_offset(i);
        for (py::ssize_t d = 0; d < count; ++d) {
            const T differential = fd::binary_differential(operation, av, bv,
                load_scalar<T>(left_row + d*da.info.strides.back()),
                load_scalar<T>(right_row + d*db.info.strides.back()));
            store_scalar(target + d*out.info.strides.back(), differential);
        }
    }
}

template<class T> void power_into(py::array input, T exponent, py::array seed, py::array output,
                                  std::optional<bool> odd) {
    TensorView<T> x(input), dx(seed), out(output, true);
    const auto count = direction_count(x, dx);
    if (out.info.shape != dx.info.shape) throw py::value_error("native power output shape mismatch");
    const bool odd_exponent = odd ? *odd : fd::odd_power(exponent);
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < x.info.size && count; ++i) {
        const auto slope = fd::scaled_power_slope(x.get(i), exponent, odd_exponent);
        const auto* seed = static_cast<const char*>(dx.info.ptr) + dx.row_offset(i);
        auto* target = static_cast<char*>(out.info.ptr) + out.row_offset(i);
        for (py::ssize_t d = 0; d < count; ++d) {
            const T differential = fd::power_differential(slope,
                load_scalar<T>(seed + d*dx.info.strides.back()));
            store_scalar(target + d*out.info.strides.back(), differential);
        }
    }
}

template<class T> py::tuple exp_product(const std::vector<py::array>& values,
                                       const std::vector<py::array>& seeds) {
    if (values.empty() || values.size() != seeds.size()) throw py::value_error("invalid exponential operands");
    std::vector<TensorView<T>> v, s;
    for (const auto& array : values) v.emplace_back(array);
    for (const auto& array : seeds) s.emplace_back(array);
    const auto count = direction_count(v[0], s[0]);
    for (std::size_t i = 1; i < v.size(); ++i)
        if (v[i].info.shape != v[0].info.shape || s[i].info.shape != s[0].info.shape)
            throw py::value_error("exponential operand shape mismatch");
    py::array_t<T> value(v[0].info.shape), tangent(s[0].info.shape);
    auto *out = value.mutable_data(), *dout = tangent.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<fd::Dual<T>> factors(v.size()-1);
        for (py::ssize_t i = 0; i < v[0].info.size; ++i) {
            for (py::ssize_t d = 0; d < std::max<py::ssize_t>(1, count); ++d) {
                for (std::size_t j = 1; j < v.size(); ++j)
                    factors[j-1] = {v[j].get(i), count ? s[j].get(i*count+d) : T(0)};
                const auto result = fd::exp_product(fd::Dual<T>(v[0].get(i), count ? s[0].get(i*count+d) : T(0)), factors);
                out[i] = result.value;
                if (count) dout[i*count+d] = result.tangent;
            }
        }
    }
    return py::make_tuple(value, tangent);
}

template<class T> py::tuple weighted_exp_mean(py::array input, py::array weights,
                                               py::array input_seed, py::array weight_seed) {
    TensorView<T> x(input), w(weights), dx(input_seed), dw(weight_seed);
    const auto count = direction_count(x, dx);
    if (x.info.ndim != 2 || w.info.shape != x.info.shape || dw.info.shape != dx.info.shape)
        throw py::value_error("weighted exponential buffer shape mismatch");
    const auto groups = x.info.shape[0], size = x.info.shape[1];
    py::array_t<T> value({groups}), tangent({groups, count});
    auto *out = value.mutable_data(), *dout = tangent.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<fd::Dual<T>> exponents(size), factors(size);
        for (py::ssize_t group = 0; group < groups; ++group) {
            for (py::ssize_t d = 0; d < std::max<py::ssize_t>(1, count); ++d) {
                for (py::ssize_t j = 0; j < size; ++j) {
                    const auto i = group*size+j;
                    exponents[j] = {x.get(i), count ? dx.get(i*count+d) : T(0)};
                    factors[j] = {w.get(i), count ? dw.get(i*count+d) : T(0)};
                }
                const auto result = fd::weighted_exp_mean(exponents, factors);
                out[group] = result.value;
                if (count) dout[group*count+d] = result.tangent;
            }
        }
    }
    return py::make_tuple(value, tangent);
}

template<class T> T scaled_exp_output(double value) {
    if constexpr (std::is_same_v<T, float>) {
        constexpr float max = std::numeric_limits<float>::max();
        // Preserve rounding to the largest finite float up to the overflow
        // midpoint, without an out-of-range C++ float conversion.
        constexpr double overflow = 0x1.ffffffp127;
        const double magnitude = std::abs(value);
        if (magnitude > max) {
            const float rounded = magnitude < overflow ? max : std::numeric_limits<float>::infinity();
            return value < 0 ? -rounded : rounded;
        }
    }
    return static_cast<T>(value);
}

template<class T> py::tuple affine_exp_product(py::array offset, const std::vector<double>& scales,
        const std::vector<py::array>& values, const std::vector<py::array>& seeds) {
    if (values.empty() || values.size() != seeds.size() || scales.size() > values.size())
        throw py::value_error("invalid affine exponential operands");
    const TensorView<T> origin(offset);
    std::vector<TensorView<T>> v, s;
    for (const auto& array : values) v.emplace_back(array);
    for (const auto& array : seeds) s.emplace_back(array);
    const auto count = direction_count(v[0], s[0]);
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i].info.shape != origin.info.shape || s[i].info.shape != s[0].info.shape)
            throw py::value_error("affine exponential operand shape mismatch");
    py::array_t<T> value(origin.info.shape), tangent(s[0].info.shape);
    auto *out = value.mutable_data(), *dout = tangent.mutable_data();
    {
        py::gil_scoped_release release;
        std::vector<fd::Dual<double>> coordinates(scales.size()), factors(v.size()-scales.size());
        for (py::ssize_t i = 0; i < origin.info.size; ++i) {
            for (py::ssize_t d = 0; d < std::max<py::ssize_t>(1, count); ++d) {
                for (std::size_t j = 0; j < v.size(); ++j) {
                    auto& term = j < scales.size() ? coordinates[j] : factors[j-scales.size()];
                    term = {v[j].get(i), count ? s[j].get(i*count+d) : 0.0};
                }
                const auto result = fd::affine_exp_product(origin.get(i), scales, coordinates, factors);
                out[i] = scaled_exp_output<T>(result.value);
                if (count) dout[i*count+d] = scaled_exp_output<T>(result.tangent);
            }
        }
    }
    return py::make_tuple(value, tangent);
}

template<class T> py::tuple weighted_scaled_exp_product(const std::vector<py::array>& operands) {
    if (operands.size() != 6) throw py::value_error("invalid weighted exponential product operands");
    const TensorView<T> x(operands[0]), gain(operands[1]), dx(operands[2]),
        dg(operands[3]), weights(operands[4]), scales(operands[5]);
    const auto count = direction_count(x, dx);
    if (gain.info.shape != x.info.shape || dg.info.shape != dx.info.shape ||
        weights.info.ndim != 1 || weights.info.shape != scales.info.shape)
        throw py::value_error("weighted exponential product shape mismatch");
    py::array_t<T> value(x.info.shape), tangent(dx.info.shape);
    auto *out = value.mutable_data(), *dout = tangent.mutable_data();
    {
        py::gil_scoped_release release;
        fd::BinaryScaled weight_sum;
        for (py::ssize_t j = 0; j < weights.info.size; ++j)
            weight_sum = weight_sum + fd::BinaryScaled(weights.get(j));
        const auto weight = [&](std::size_t j) { return weights.get(j); };
        const auto scale = [&](std::size_t j) { return scales.get(j); };
        for (py::ssize_t i = 0; i < x.info.size; ++i) {
            for (py::ssize_t d = 0; d < std::max<py::ssize_t>(1, count); ++d) {
                const auto k = i*count+d;
                const auto result = fd::weighted_scaled_exp_product(
                    {x.get(i), count ? dx.get(k) : 0.0}, {gain.get(i), count ? dg.get(k) : 0.0},
                    weight, scale, weights.info.size, weight_sum);
                out[i] = scaled_exp_output<T>(result.value);
                if (count) dout[k] = scaled_exp_output<T>(result.tangent);
            }
        }
    }
    return py::make_tuple(value, tangent);
}

template<class T> py::array_t<T> sum_product_differential(py::array left, py::array right,
                                                         py::array left_seed, py::array right_seed) {
    TensorView<T> a(left), b(right), da(left_seed), db(right_seed);
    const auto count = direction_count(a, da);
    if (a.info.ndim != 2 || b.info.shape != a.info.shape || db.info.shape != da.info.shape)
        throw py::value_error("contraction buffer shape mismatch");
    const auto groups = a.info.shape[0], size = a.info.shape[1];
    py::array_t<T> result({groups, count});
    auto *out = result.mutable_data();
    py::gil_scoped_release release;
    for (py::ssize_t group = 0; group < groups; ++group) {
        for (py::ssize_t d = 0; d < count; ++d) {
            T total = T(0);
            for (py::ssize_t j = 0; j < size; ++j) {
                const auto i = group*size+j;
                total += fd::binary_differential(fd::Binary::multiply, a.get(i), b.get(i),
                                                 da.get(i*count+d), db.get(i*count+d));
            }
            out[group*count+d] = total;
        }
    }
    return result;
}

// NumPy owns the optimized matrix backend; differentiation remains here. Values
// arrive as matrices with batch axes, left seeds pack (row,direction), and right
// seeds pack (column,direction). This keeps all directions in two BLAS calls.
static py::array matmul_differential(py::array a, py::array b, py::object left_seed,
                                     py::object right_seed, std::vector<py::ssize_t> shape,
                                     py::ssize_t count) {
    auto np = py::module_::import("numpy");
    auto batch = np.attr("broadcast_shapes")(
        a.attr("shape")[py::slice(0, -2, 1)], b.attr("shape")[py::slice(0, -2, 1)]
    ).cast<std::vector<py::ssize_t>>();
    const auto rows = a.shape(a.ndim()-2), columns = b.shape(b.ndim()-1);
    auto left_shape = batch;
    left_shape.insert(left_shape.end(), {rows, count, columns});
    auto right_shape = batch;
    right_shape.insert(right_shape.end(), {rows, columns, count});
    py::object tangent = py::none();
    if (!left_seed.is_none()) {
        auto product = np.attr("matmul")(left_seed, b).attr("reshape")(py::cast(left_shape));
        tangent = np.attr("moveaxis")(product, -2, -1);
    }
    if (!right_seed.is_none()) {
        auto product = np.attr("matmul")(a, right_seed).attr("reshape")(py::cast(right_shape));
        if (tangent.is_none()) tangent = product;
        else tangent = np.attr("add")(tangent, product);
    }
    if (tangent.is_none()) throw py::value_error("a differentiated matrix needs seeds");
    shape.push_back(count);
    return tangent.attr("reshape")(py::cast(shape)).cast<py::array>();
}

template<class T> void bind_precision(py::module_& module) {
    module.def("unary_into", &unary_into<T>, py::arg("operation"), py::arg("input").noconvert(),
               py::arg("value").noconvert(), py::arg("seed").noconvert(), py::arg("output").noconvert());
    module.def("binary_into", &binary_into<T>, py::arg("operation"), py::arg("left").noconvert(),
               py::arg("right").noconvert(), py::arg("left_seed").noconvert(),
               py::arg("right_seed").noconvert(), py::arg("output").noconvert());
    module.def("power_into", &power_into<T>, py::arg("input").noconvert(), py::arg("exponent"),
               py::arg("seed").noconvert(), py::arg("output").noconvert(), py::arg("odd") = py::none());
    module.def("exp_product", &exp_product<T>);
    module.def("affine_exp_product", &affine_exp_product<T>);
    module.def("weighted_scaled_exp_product", &weighted_scaled_exp_product<T>);
    module.def("weighted_exp_mean", &weighted_exp_mean<T>);
    module.def("sum_product_differential", &sum_product_differential<T>);
}

// Precision dispatch is explicit; py::array does not select template overloads.
PYBIND11_MODULE(forwarddiff_native, module, py::mod_gil_not_used()) {
    py::enum_<fd::Unary>(module, "Unary")
        .value("negative", fd::Unary::negative).value("exp", fd::Unary::exp)
        .value("expm1", fd::Unary::expm1).value("log", fd::Unary::log)
        .value("log1p", fd::Unary::log1p).value("sqrt", fd::Unary::sqrt)
        .value("sin", fd::Unary::sin).value("cos", fd::Unary::cos)
        .value("exprel", fd::Unary::exprel).value("sinc", fd::Unary::sinc);
    py::enum_<fd::Binary>(module, "Binary")
        .value("add", fd::Binary::add).value("subtract", fd::Binary::subtract)
        .value("multiply", fd::Binary::multiply).value("divide", fd::Binary::divide);
    module.def("matmul_differential", &matmul_differential);
    auto single = module.def_submodule("single");
    auto double_precision = module.def_submodule("double");
    bind_precision<float>(single);
    bind_precision<double>(double_precision);
}
