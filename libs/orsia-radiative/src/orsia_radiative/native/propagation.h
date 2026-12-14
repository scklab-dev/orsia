#pragma once
#include "buffers.h"

namespace orsia::radiative {
// Source constant within each layer. Expm1 retains optically thin emission.
template<class Real>
Real schwarzschild_step(Real incoming, Real source, Real tau) {
    using std::exp; using std::expm1;
    // Use the complement only when it does not cancel the small coefficient.
    using T = Scalar<Real>;
    const bool thin = fd::primal(tau) < T(0.6931471805599453);
    const Real small = thin ? -expm1(-tau) : exp(-tau);
    const Real trans = thin ? T(1) - small : small;
    const Real absorbed = thin ? small : T(1) - small;
    return trans * incoming + absorbed * source;
}

inline auto schwarzschild(const py::tuple& entries, Index width, Index layers, Index points, double mu) {
    return dispatch(entries, [&](auto scalar) {
        using T = decltype(scalar);
        const T cosine = checked_mu<T>(mu);
        const Field layer_field{{layers, points}};
        const auto b = inputs<T, 3>(entries, width, {layer_field, layer_field, Field{{points}}});
        return spectrum<T>(points, 1, width, true, evaluate_points([&](auto real, auto out, Index p, Index k) {
            using Real = decltype(real);
            Real value = b[2].template read<Real>(p, k);
            for (Index layer = 0; layer < layers; ++layer) {
                const Index i = layer * points + p;
                value = schwarzschild_step(value, b[1].template read<Real>(i, k), b[0].template read<Real>(i, k) / cosine);
            }
            out.write(0, p, k, value);
        }));
    });
}

struct PlanckSpectrum {
    double numerator_log, exponent_log;

    PlanckSpectrum(double point, bool wavenumber) {
        // SI defining constants; density is per nm or per inverse centimetre.
        constexpr double h = 6.62607015e-34, c = 299792458.0, kb = 1.380649e-23;
        const double log_point = std::log(point);
        if (wavenumber) {
            numerator_log = std::log(2 * h * c * c * 1e8) + 3 * log_point;
            exponent_log = std::log(100 * h * c / kb) + log_point;
        } else {
            numerator_log = std::log(2 * h * c * c * 1e36) - 5 * log_point;
            exponent_log = std::log(1e9 * h * c / kb) - log_point;
        }
    }

    template<class Real> Real operator()(Real temperature) const {
        // Evaluate the local source in double, then round it and its direction
        // once before transport. The log formula subtracts large terms.
        using T = Scalar<Real>;
        const double t = fd::primal(temperature);
        const double log_x = exponent_log - std::log(t);
        const double x = std::exp(log_x);
        const double log_denominator = log_x < -36.0 ? log_x : x + std::log(-std::expm1(-x));
        const double log_value = numerator_log - log_denominator;
        const double value = std::exp(log_value);
        if constexpr (std::is_floating_point_v<Real>) return round_source<T>(value);
        else {
            if (temperature.tangent == 0 || !std::isfinite(x)) return {round_source<T>(value), T(0)};
            const double log_factor = log_x < -36.0 ? 0.0 : log_x - std::log(-std::expm1(-x));
            const double log_slope = log_value + log_factor - std::log(t);
            const double seed = temperature.tangent;
            const double tangent = std::copysign(std::exp(log_slope + std::log(std::abs(seed))), seed);
            return {round_source<T>(value), round_source<T>(tangent)};
        }
    }

    template<class T> static T round_source(double value) {
        if (!(std::abs(value) <= std::numeric_limits<T>::max()))
            throw std::invalid_argument("Planck source or direction exceeds finite support in the input dtype");
        return T(value);
    }
};

template<class Real>
Real downwelling(const std::vector<Real>& depth, const std::vector<Real>& source,
                 const double* rule, Index order) {
    Real flux{};
    using T = Scalar<Real>;
    for (Index j = 0; j < order; ++j) {
        const T mu = T(rule[2 * j]);
        Real ray{};
        for (std::size_t l = depth.size(); l-- > 0;)
            ray = schwarzschild_step(ray, source[l], depth[l] / mu);
        flux += (T(rule[2 * j + 1]) * mu) * ray;
    }
    return flux;
}

template<class T>
struct ThermalGeometry { bool wavenumber; T mu; const double* rule; Index order; };

template<class Real>
struct ThermalColumn {
    using T = Scalar<Real>;
    std::vector<Real> depth, source;

    std::array<Real, 3> evaluate(const std::array<Samples, 6>& b, const ThermalGeometry<T>& geometry,
                                Index p, Index points, Index k) {
        using std::exp;
        const PlanckSpectrum planck(b[0].read<T>(p, k), geometry.wavenumber);
        const Real emissivity = b[4].template read<Real>(p, k);
        Real atmosphere{}, total{};
        bool active_depth = false;
        for (Index l = 0; l < static_cast<Index>(depth.size()); ++l) {
            const Index i = l * points + p;
            depth[l] = b[1].template read<Real>(i, k) + b[5].template read<Real>(i, k);
            active_depth = active_depth || !fd::zero(depth[l]);
            total += depth[l];
            source[l] = planck(b[2].template read<Real>(l, k));
            atmosphere = schwarzschild_step(atmosphere, source[l], depth[l] / geometry.mu);
        }
        const Real trans = exp(-total / geometry.mu);
        const Real surface = trans * emissivity * planck(b[3].template read<Real>(0, k));
        const Real rho = T(1) - emissivity;
        const Real reflected = !fd::zero(rho) && active_depth
            ? trans * rho * downwelling(depth, source, geometry.rule, geometry.order) : Real{};
        return {surface, atmosphere, reflected};
    }
};

inline auto thermal_column(const py::tuple& entries, Index width, Index layers, Index points,
                           bool wavenumber, double mu, py::handle rule, bool terms) {
    const auto q = checked_rule(rule, 2);
    if (q.shape[0] < 2) throw std::invalid_argument("native thermal quadrature needs at least two rows");
    return dispatch(entries, [&](auto scalar) {
        using T = decltype(scalar);
        const auto b = inputs<T, 6>(entries, width, {Field{{points}, Field::fixed}, Field{{layers, points}},
            Field{{layers}}, Field{{}}, Field{{points}}, Field{{layers, points}, Field::optional}});
        const ThermalGeometry<T> geometry{wavenumber, checked_mu<T>(mu), static_cast<const double*>(q.ptr), q.shape[0]};
        return spectrum<T>(points, terms ? 3 : 1, width, !terms, [&](auto real, auto out) {
            using Real = decltype(real);
            ThermalColumn<Real> scratch{std::vector<Real>(layers), std::vector<Real>(layers)};
            for (Index k = 0; k < std::max(Index(1), width); ++k) for (Index p = 0; p < points; ++p) {
                const auto r = scratch.evaluate(b, geometry, p, points, k);
                if (terms) for (Index j = 0; j < 3; ++j) out.write(j, p, k, r[j]);
                else out.write(0, p, k, r[0] + r[1] + r[2]);
            }
        });
    });
}
}
