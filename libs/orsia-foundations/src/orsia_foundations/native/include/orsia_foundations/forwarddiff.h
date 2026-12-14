/* First-order real arithmetic shared by native models and the Python buffer API.
 * Dual<T> holds one value and one directional differential of the same precision.
 * It owns both scalars, allocates no storage and carries no Python or global state.
 * Multiple directions are independent evaluations; callers own their storage.
 * Mathematical domain and finite-output policies belong to the public boundary.
 */
#ifndef ORSIA_NUMERICS_FORWARDDIFF_H
#define ORSIA_NUMERICS_FORWARDDIFF_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <type_traits>

namespace orsia_foundations::forwarddiff {
enum class Unary { negative, exp, expm1, log, log1p, sqrt, sin, cos, exprel, sinc };
enum class Binary { add, subtract, multiply, divide };

template<class T> struct Dual {
    T value;
    T tangent;
    Dual(T v = T(0), T d = T(0)) : value(v), tangent(d) {}
};

template<class T> T primal(T x) { return x; }
template<class T> T primal(Dual<T> x) { return x.value; }
template<class T> bool zero(T x) { return x == T(0); }
template<class T> bool zero(Dual<T> x) { return x.value == T(0) && x.tangent == T(0); }
template<class T> bool identical(T a, T b) { return a == b; }
template<class T> bool identical(Dual<T> a, Dual<T> b) {
    return a.value == b.value && a.tangent == b.tangent;
}
template<class T> bool finite(T x) { return std::isfinite(x); }
template<class T> bool finite(Dual<T> x) {
    return std::isfinite(x.value) && std::isfinite(x.tangent);
}

template<class T> T exprel_value(T x) {
    if (x == T(0)) return T(1);
    if (x > std::log(std::numeric_limits<T>::max()))
        return std::exp(x - std::log(x)) - T(1) / x;
    return std::expm1(x) / x;
}

template<class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
T exprel(T x) { return exprel_value(x); }

template<class T> T sinc_value(T x) {
    constexpr double pi = 3.14159265358979323846;
    const T z = T(pi) * x;
    return x == T(0) ? T(1) : std::sin(z) / z;
}

template<class T> T exprel_slope(T x, T value) {
    if (x == T(0)) return T(0.5);
    if (std::abs(x) <= T(0.125)) {
        T coefficient = T(10.0 / 39916800.0), result = coefficient;
        for (int n = 8; n >= 0; --n) {
            coefficient *= T((n + 1.0) * (n + 3.0) / (n + 2.0));
            result = result * x + coefficient;
        }
        return result;
    }
    if (x > T(1)) return value * (T(1) - T(1) / x) + T(1) / x;
    return (std::exp(x) - value) / x;
}

template<class T> T sinc_slope(T x, T value) {
    constexpr double pi = 3.14159265358979323846;
    const T z = T(pi) * x;
    if (std::abs(x) <= T(0.125)) {
        T coefficient = T(-14.0 / 1307674368000.0), result = coefficient;
        for (int m = 6; m >= 1; --m) {
            coefficient *= T(-double(m) * (2*m+3) * (2*m+2) / (m+1));
            result = result * z * z + coefficient;
        }
        return T(pi) * z * result;
    }
    return (std::cos(z) - value) / x;
}

template<class T> T unary_slope(Unary operation, T x, T value) {
    switch (operation) {
        case Unary::negative: return T(-1);
        case Unary::exp: return value;
        case Unary::expm1: return std::exp(x);
        case Unary::log: return T(1) / x;
        case Unary::log1p: return T(1) / (T(1) + x);
        case Unary::sqrt: return T(0.5) / value;
        case Unary::sin: return std::cos(x);
        case Unary::cos: return -std::sin(x);
        case Unary::exprel: return exprel_slope(x, value);
        case Unary::sinc: return sinc_slope(x, value);
    }
    return std::numeric_limits<T>::quiet_NaN();
}

template<class T> T exponential_differential(T exponent, T seed, T exponential) {
    if (seed == T(0) || exponent == -std::numeric_limits<T>::infinity()) return T(0);
    const T direct = exponential * seed;
    if (exponential >= std::numeric_limits<T>::min() && std::isfinite(direct)
        && std::abs(direct) >= std::numeric_limits<T>::min()) return direct;
    return std::copysign(std::exp(exponent + std::log(std::abs(seed))), seed);
}

template<class T> T unary_differential(Unary operation, T x, T value, T seed, T slope) {
    // Divide the seed directly: a reciprocal can overflow on subnormal inputs.
    switch (operation) {
        case Unary::exp:
        case Unary::expm1: return exponential_differential(x, seed, slope);
        case Unary::log: return seed / x;
        case Unary::log1p: return seed / (T(1) + x);
        case Unary::sqrt: return seed / (T(2) * value);
        case Unary::exprel:
            // At large negative x, phi' can underflow while phi'*seed is normal.
            if (x < T(-0.125) && std::abs(slope) < std::numeric_limits<T>::min())
                return (std::exp(x) - value) * (seed / x);
            return slope * seed;
        default: return slope * seed;
    }
}

template<class T> T unary_differential(Unary operation, T x, T value, T seed) {
    return unary_differential(operation, x, value, seed, unary_slope(operation, x, value));
}

template<class T> T binary_differential(Binary operation, T a, T b, T da, T db) {
    switch (operation) {
        case Binary::add: return da + db;
        case Binary::subtract: return da - db;
        case Binary::multiply: return (da == T(0) ? T(0) : b * da) + (db == T(0) ? T(0) : a * db);
        case Binary::divide: return db == T(0) ? da / b : (da - (a / b) * db) / b;
    }
    return std::numeric_limits<T>::quiet_NaN();
}

template<class T> Dual<T> operator+(Dual<T> a, Dual<T> b) {
    return {a.value + b.value, binary_differential(Binary::add, a.value, b.value, a.tangent, b.tangent)};
}
template<class T> Dual<T> operator-(Dual<T> a, Dual<T> b) {
    return {a.value - b.value, binary_differential(Binary::subtract, a.value, b.value, a.tangent, b.tangent)};
}
template<class T> Dual<T> operator*(Dual<T> a, Dual<T> b) {
    return {a.value * b.value, binary_differential(Binary::multiply, a.value, b.value, a.tangent, b.tangent)};
}
template<class T> Dual<T> operator/(Dual<T> a, Dual<T> b) {
    return {a.value / b.value, binary_differential(Binary::divide, a.value, b.value, a.tangent, b.tangent)};
}
template<class T> Dual<T> operator-(Dual<T> a) { return {-a.value, -a.tangent}; }
template<class T> Dual<T>& operator+=(Dual<T>& a, Dual<T> b) { a = a + b; return a; }
template<class T> Dual<T>& operator-=(Dual<T>& a, Dual<T> b) { a = a - b; return a; }
template<class T> Dual<T>& operator*=(Dual<T>& a, Dual<T> b) { a = a * b; return a; }
template<class T> Dual<T>& operator/=(Dual<T>& a, Dual<T> b) { a = a / b; return a; }

// Keep scalar syntax usable in templated physical laws without a second rule.
#define ORSIA_DUAL_SCALAR(OP) \
 template<class T> Dual<T> operator OP(Dual<T> a, T b) { return a OP Dual<T>(b); } \
 template<class T> Dual<T> operator OP(T a, Dual<T> b) { return Dual<T>(a) OP b; }
ORSIA_DUAL_SCALAR(+)
ORSIA_DUAL_SCALAR(-)
ORSIA_DUAL_SCALAR(*)
ORSIA_DUAL_SCALAR(/)
#undef ORSIA_DUAL_SCALAR

#define ORSIA_DUAL_UNARY(NAME, VALUE) \
 template<class T> Dual<T> NAME(Dual<T> x) { \
     const T value = VALUE; \
     return {value, unary_differential(Unary::NAME, x.value, value, x.tangent)}; \
 }
ORSIA_DUAL_UNARY(exp, std::exp(x.value))
ORSIA_DUAL_UNARY(expm1, std::expm1(x.value))
ORSIA_DUAL_UNARY(log, std::log(x.value))
ORSIA_DUAL_UNARY(log1p, std::log1p(x.value))
ORSIA_DUAL_UNARY(sqrt, std::sqrt(x.value))
ORSIA_DUAL_UNARY(sin, std::sin(x.value))
ORSIA_DUAL_UNARY(cos, std::cos(x.value))
ORSIA_DUAL_UNARY(exprel, exprel_value(x.value))
ORSIA_DUAL_UNARY(sinc, sinc_value(x.value))
#undef ORSIA_DUAL_UNARY

/* Signed logarithmic magnitude keeps exponentials and products representable
 * until the final conversion. A zero sign is canonical exact zero; its logarithm
 * is ignored. This also represents signed differentials at zero primal factors.
 */
template<class T> struct SignedLog {
    T magnitude;
    int sign;
};
template<class T> SignedLog<T> signed_log(T x) {
    return {std::log(std::abs(x)), (x > T(0)) - (x < T(0))};
}
template<class T> SignedLog<T> operator*(SignedLog<T> a, SignedLog<T> b) {
    return {a.magnitude + b.magnitude, a.sign * b.sign};
}
template<class T> SignedLog<T> operator+(SignedLog<T> a, SignedLog<T> b) {
    if (!a.sign) return b;
    if (!b.sign) return a;
    if (a.magnitude < b.magnitude) std::swap(a, b);
    const T difference = b.magnitude - a.magnitude;
    if (a.sign == b.sign) return {a.magnitude + std::log1p(std::exp(difference)), a.sign};
    if (difference == T(0)) return {T(0), 0};
    return {a.magnitude + std::log(-std::expm1(difference)), a.sign};
}
template<class T> T signed_exp(SignedLog<T> x, T exponent = T(0)) {
    return x.sign ? T(x.sign) * std::exp(exponent + x.magnitude) : T(0);
}

// Keep exponent scaling inside the fused operation so finite seeds need not
// overflow before attenuation. Factors may be a vector or a fixed-size array.
template<class Real, class Factors>
Real exp_product_scaled(Real exponent, decltype(primal(exponent)) scale, const Factors& factors) {
    using T = decltype(primal(exponent));
    SignedLog<T> product{T(0), 1}, differential{T(0), 0};
    T direct_product = T(1);
    bool direct_supported = true;
    for (const auto factor : factors) {
        const auto value = signed_log(primal(factor));
        if constexpr (!std::is_floating_point_v<Real>)
            differential = differential * value + product * signed_log(factor.tangent);
        product = product * value;
        direct_product *= primal(factor);
        direct_supported = direct_supported && std::isfinite(direct_product)
            && (product.sign == 0 || std::abs(direct_product) >= std::numeric_limits<T>::min());
    }
    const T x = primal(exponent) * scale;
    const T direct = direct_product * std::exp(x);
    const T value = direct_supported && std::isfinite(direct)
        && (product.sign == 0 || std::abs(direct) >= std::numeric_limits<T>::min())
        ? direct : signed_exp(product, x);
    if constexpr (std::is_floating_point_v<Real>) return value;
    else {
        differential = differential + product * signed_log(exponent.tangent) * signed_log(scale);
        return {value, signed_exp(differential, x)};
    }
}

template<class T> Dual<T> exp_product(Dual<T> exponent, const std::vector<Dual<T>>& factors) {
    return exp_product_scaled(exponent, T(1), factors);
}

// Binary scaling postpones rounding at IEEE exponent limits during affine
// sums and products. Unlike logs, it retains the input mantissas in cancellation.
template<class T> struct Scaled {
    T fraction;
    std::int64_t exponent;

    Scaled(T value = T(0), std::int64_t scale = 0) {
        int shift = 0;
        fraction = std::frexp(value, &shift);
        exponent = scale + shift;
    }

    T rounded() const {
        // These bounds also keep the conversion to int safe.
        using Limits = std::numeric_limits<T>;
        if (!fraction || exponent < Limits::min_exponent - Limits::digits)
            return std::copysign(T(0), fraction);
        if (exponent > Limits::max_exponent) return std::copysign(Limits::infinity(), fraction);
        return std::scalbn(fraction, static_cast<int>(exponent));
    }
};

using BinaryScaled = Scaled<double>;

inline bool operator==(BinaryScaled a, BinaryScaled b) {
    return a.fraction == b.fraction && (!a.fraction || a.exponent == b.exponent);
}

inline BinaryScaled operator+(BinaryScaled a, BinaryScaled b) {
    if (!a.fraction) return b;
    if (!b.fraction) return a;
    if (a.exponent < b.exponent) std::swap(a, b);
    // The difference of two ordered signed exponents fits in uint64_t.
    const auto shift = static_cast<std::uint64_t>(a.exponent)
        - static_cast<std::uint64_t>(b.exponent);
    if (shift > 54) return a;
    return {a.fraction + std::scalbn(b.fraction, -static_cast<int>(shift)), a.exponent};
}

inline BinaryScaled operator-(BinaryScaled a, BinaryScaled b) {
    b.fraction = -b.fraction;
    return a + b;
}

template<class T> Scaled<T> operator*(Scaled<T> a, Scaled<T> b) {
    return {a.fraction * b.fraction, a.exponent + b.exponent};
}

template<class T> Scaled<T> operator/(Scaled<T> a, Scaled<T> b) {
    return {a.fraction / b.fraction, a.exponent - b.exponent};
}

template<class T> bool odd_power(T exponent) {
    return std::fmod(std::abs(exponent), T(2)) == T(1);
}

// Keep the slope's binary scale separate until it is combined with the seed.
// The sign at negative bases follows the original exponent's parity, not p-1.
inline BinaryScaled scaled_power_slope(double x, double exponent, bool odd) {
    if (exponent == 0.0 || exponent == 1.0) return {exponent};
    const double base = std::abs(x);
    const double p_minus_one = exponent - 1.0;
    const double power = std::pow(base, p_minus_one);
    const double coefficient = std::signbit(x) && !odd ? -exponent : exponent;
    if (std::isnormal(power)) return BinaryScaled(coefficient) * BinaryScaled(power);

    // A quarter power fits in normal binary64 whenever the full power can
    // contribute a representable tangent after scaling by two finite operands.
    const double quarter_power = std::pow(base, p_minus_one * 0.25);
    if (std::isinf(quarter_power)) return {coefficient, 4096};
    const auto half_power = BinaryScaled(quarter_power) * BinaryScaled(quarter_power);
    return BinaryScaled(coefficient) * half_power * half_power;
}

inline Scaled<float> scaled_power_slope(float x, float exponent, bool odd) {
    if (exponent == 0.0f || exponent == 1.0f) return {exponent};
    const float base = std::abs(x);
    const float coefficient = std::signbit(x) && !odd ? -exponent : exponent;
    if (base == 0.0f) return {coefficient * std::pow(base, exponent - 1.0f)};

    // Use p * |x|^p / |x|: p - 1 need not be representable in binary32.
    const auto prefactor = Scaled(coefficient) / Scaled(base);
    const float power = std::pow(base, exponent);
    if (std::isnormal(power)) return prefactor * Scaled(power);

    // Divide the exponent by eight before the power. If the full power can
    // survive combination with p, 1/|x| and the seed in binary32, its eighth
    // root is normal. Repeated squaring restores the scale without overflowing.
    const float root = std::pow(base, exponent * 0.125f);
    if (std::isinf(root)) return {prefactor.fraction, 1024};
    const auto square = Scaled(root) * Scaled(root);
    const auto fourth = square * square;
    return prefactor * fourth * fourth;
}

template<class T> T power_differential(Scaled<T> slope, T seed) {
    return (slope * Scaled(seed)).rounded();
}

template<class T> Dual<T> pow(Dual<T> x, T exponent) {
    const T value = std::pow(x.value, exponent);
    if (std::isnan(value)) return {value, value};
    return {value,
        power_differential(scaled_power_slope(x.value, exponent, odd_power(exponent)), x.tangent)};
}

template<class T> T power_slope(T x, T exponent) {
    return pow(Dual<T>{x, T(1)}, exponent).tangent;
}

inline BinaryScaled binary_scaled_exp(double x) {
    // Inputs in this range already exceed the possible binary exponents of
    // a product with any realizable number of finite factors.
    if (x < -1e19) return {};
    if (x > 1e19) return {0.5, INT64_C(8000000000000000000)};
    constexpr double log2_high = 0.6931471803691238;
    constexpr double log2_low = 1.9082149292705877e-10;
    const double k = std::floor(x / (log2_high + log2_low));
    if (k < -8e18) return {};
    if (k > 8e18) return {0.5, INT64_C(8000000000000000000)};
    const double remainder = std::fma(-k, log2_low, std::fma(-k, log2_high, x));
    return {std::exp(remainder), static_cast<std::int64_t>(k)};
}

inline Dual<BinaryScaled> exp(Dual<BinaryScaled> exponent) {
    const auto amplitude = binary_scaled_exp(exponent.value.rounded());
    return {amplitude, amplitude * exponent.tangent};
}

inline Dual<BinaryScaled> lift_scaled(Dual<double> x) { return {x.value, x.tangent}; }

inline Dual<double> round_scaled(Dual<BinaryScaled> x) {
    return {x.value.rounded(), x.tangent.rounded()};
}

// Evaluate exp(offset + sum(x_i * scale_i)) * product(factors). Both value
// and direction stay scaled until they reach the output boundary.
inline Dual<double> affine_exp_product(double offset, const std::vector<double>& scales,
        const std::vector<Dual<double>>& coordinates, const std::vector<Dual<double>>& factors) {
    Dual<BinaryScaled> exponent = BinaryScaled(offset);
    for (std::size_t i = 0; i < coordinates.size(); ++i)
        exponent += lift_scaled(coordinates[i]) * BinaryScaled(scales[i]);
    auto result = exp(exponent);
    for (const auto& factor : factors)
        result *= lift_scaled(factor);
    return round_scaled(result);
}

// Gain times the normalized weighted mean of exp(coordinate * scale_i).
// Weights and scales are fixed; source and coordinate use the same Dual algebra.
template<class Weights, class Scales>
Dual<double> weighted_scaled_exp_product(Dual<double> coordinate, Dual<double> gain,
        const Weights& weights, const Scales& scales, std::size_t size, BinaryScaled weight_sum) {
    Dual<BinaryScaled> sum;
    const auto x = lift_scaled(coordinate);
    for (std::size_t i = 0; i < size; ++i) {
        const BinaryScaled weight(weights(i));
        if (weight.fraction) sum += exp(x * BinaryScaled(scales(i))) * weight;
    }
    return round_scaled((sum * lift_scaled(gain)) / weight_sum);
}

// Balanced reduction limits accumulated log-roundoff on long spectral grids.
// The caller-owned terms are overwritten and may be reused for another sum.
template<class T> SignedLog<T> signed_logsum(std::vector<SignedLog<T>>& terms) {
    if (terms.empty()) return {T(0), 0};
    for (std::size_t width = 1; width < terms.size(); width *= 2)
        for (std::size_t i = 0; i + width < terms.size(); i += 2*width)
            terms[i] = terms[i] + terms[i+width];
    return terms[0];
}

template<class T> Dual<T> weighted_exp_mean(const std::vector<Dual<T>>& x,
                                          const std::vector<Dual<T>>& weights) {
    T anchor = -std::numeric_limits<T>::infinity();
    T weight_shift = anchor;
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (weights[i].value > T(0)) {
            anchor = std::max(anchor, x[i].value);
            weight_shift = std::max(weight_shift, std::log(weights[i].value));
        }
    }
    std::vector<SignedLog<T>> terms(x.size()), numerator_terms(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const T log_weight = std::log(weights[i].value) - weight_shift;
        const int positive = weights[i].value > T(0) ? 1 : 0;
        terms[i] = {log_weight, positive};
        numerator_terms[i] = {x[i].value - anchor + log_weight, positive};
    }
    const auto total = signed_logsum(terms), numerator = signed_logsum(numerator_terms);
    const T mean_relative = numerator.magnitude - total.magnitude;
    const T log_total = weight_shift + total.magnitude;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const T log_fraction = std::log(weights[i].value) - weight_shift - total.magnitude;
        terms[i] = SignedLog<T>{x[i].value + log_fraction, weights[i].value > T(0) ? 1 : 0} * signed_log(x[i].tangent);
        const T shifted = x[i].value - anchor, difference = shifted - mean_relative;
        const T log_difference = anchor + std::max(shifted, mean_relative)
            + std::log(-std::expm1(-std::abs(difference)));
        numerator_terms[i] = SignedLog<T>{log_difference - log_total, (difference > T(0)) - (difference < T(0))}
                           * signed_log(weights[i].tangent);
    }
    return {std::exp(anchor + mean_relative), signed_exp(signed_logsum(terms) + signed_logsum(numerator_terms))};
}
} // namespace orsia_foundations::forwarddiff
#endif
