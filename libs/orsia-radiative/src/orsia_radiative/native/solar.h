#pragma once
#include "products.h"

namespace orsia::radiative {
struct SolarControls { Index order, subdivisions, moments; };
using Vector = std::array<double, 3>;

inline double dot(Vector a, Vector b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

inline std::array<double, 7> rayleigh_basis(Vector v) {
    const auto [x, y, z] = v;
    return {1.0, x*x, y*y, z*z, x*y, x*z, y*z};
}

inline double rayleigh(double cosine) { return 0.75 * (1.0 + cosine*cosine); }

template<class T>
struct SolarGeometry {
    T mu0, muv;
    std::vector<T> mu, weight, ray_beam, unique_mu;
    std::vector<double> beam_cosine, cosine;
    std::vector<Index> zenith_index;
    std::vector<T> incoming, outgoing;

    SolarGeometry(const Vector& angles, const double* quadrature, Index angular, bool aerosol) {
        const auto [solar, view, azimuth] = angles;
        const double sun_cosine = std::cos(solar), view_cosine = std::cos(view);
        mu0 = T(sun_cosine);
        muv = T(view_cosine);
        if (!angular) return;
        const Vector beam{-std::sin(solar), 0.0, -sun_cosine};
        std::vector<Vector> vectors;
        for (Index j = 0; j < angular; ++j) {
            const auto* q = quadrature + 4*j;
            vectors.push_back({q[0], q[1], q[2]});
            weight.push_back(q[3]);
            auto basis = rayleigh_basis(vectors.back());
            for (double& term : basis) term *= q[3];
            incoming.insert(incoming.end(), basis.begin(), basis.end());
        }
        vectors.push_back({std::sin(view)*std::cos(azimuth), std::sin(view)*std::sin(azimuth), view_cosine});
        const Index dirs = angular+1;
        outgoing.resize(product(7, dirs));
        for (Index d = 0; d < dirs; ++d) {
            const auto& v = vectors[d];
            mu.push_back(v[2]);
            auto found = std::find(unique_mu.begin(), unique_mu.end(), mu.back());
            zenith_index.push_back(found - unique_mu.begin());
            if (found == unique_mu.end()) unique_mu.push_back(v[2]);
            beam_cosine.push_back(dot(v, beam));
            ray_beam.push_back(rayleigh(beam_cosine.back()));
            auto basis = rayleigh_basis(v);
            for (Index j = 0; j < 7; ++j) outgoing[j*dirs+d] = basis[j] * (j < 4 ? 0.75 : 1.5);
        }
        if (aerosol) {
            cosine.reserve(product(angular, angular + 1));
            for (Index j = 0; j < angular; ++j)
                for (const auto& v : vectors) cosine.push_back(dot(vectors[j], v));
        }
    }
};

template<class Real>
struct AerosolPhase {
    using T = Scalar<Real>;
    Real g, forward{};
    std::vector<Real> coefficients;

    AerosolPhase(Real asymmetry, Index moments) : g(asymmetry) {
        if (moments && fd::primal(g) > T(0)) {
            using std::pow;
            forward = pow(g, T(moments));
            Real power = T(1);
            for (Index j = 0; j < moments; ++j) {
                coefficients.push_back((T(2)*T(j) + T(1)) * (power - forward) / (T(1) - forward));
                power *= g;
            }
        }
    }

    Real operator()(double cosine) const {
        const double x = std::clamp(cosine, -1.0, 1.0);
        if (coefficients.empty()) {
            using std::sqrt;
            const bool forward_peak = fd::primal(g) >= T(0);
            const Real magnitude = forward_peak ? g : -g;
            const Real gap = T(1) - magnitude;
            const T distance = T(forward_peak ? 1.0 - x : 1.0 + x);
            const Real base = gap*gap + (T(2)*distance)*magnitude;
            return (gap * (T(1) + magnitude)) / (base * sqrt(base));
        }
        // Clenshaw recurrence for the Delta-M residual Legendre series.
        Index j = static_cast<Index>(coefficients.size()) - 1;
        Real c0 = coefficients[j-1], c1 = coefficients[j];
        for (; j >= 2; --j) {
            const Real next = coefficients[j-2] - c1 * (T(j-1) / T(j));
            c1 = c0 + c1 * (T(x) * (T(2)*T(j)-T(1)) / T(j));
            c0 = next;
        }
        return c0 + c1*T(x);
    }
};

template<class Real> Real exponential_mean(Real a, Real b) {
    using std::exp;
    if (fd::primal(a) < fd::primal(b)) std::swap(a, b);
    if (fd::primal(a) == -std::numeric_limits<Scalar<Real>>::infinity()) return Real{};
    return exp(a) * fd::exprel(b-a);
}

template<class Real>
struct CellWeights {
    using T = Scalar<Real>;
    Real trans, half_trans, diffuse, half_diffuse, beam, half_beam;

    CellWeights(Real tau, Real top, Real bottom, T mu) {
        using std::exp;
        const T airmass = T(1) / std::abs(mu);
        const Real slant = -tau * airmass;
        const Real entry = mu > 0 ? bottom : top;
        const Real exit = mu > 0 ? top : bottom;
        trans = exp(slant);
        half_trans = exp(T(0.5)*slant);
        diffuse = airmass * fd::exprel(slant);
        half_diffuse = T(0.5)*airmass * fd::exprel(T(0.5)*slant);
        beam = airmass * exponential_mean(entry + slant, exit);
        half_beam = T(0.5)*airmass * exponential_mean(entry + T(0.5)*slant, T(0.5)*top + T(0.5)*bottom);
    }
};

template<class Real>
struct LayerOptics {
    Real depth, ray, dust;
    AerosolPhase<Real> phase;
};

struct ColumnPoint {
    const std::array<Samples, 7>& buffers;
    Index point, points, direction;

    template<class Real> Real read(Index field, Index layer = 0) const {
        return buffers[field].read<Real>(layer * points + point, direction);
    }
};

template<class Real>
struct SolarColumn {
    using T = Scalar<Real>;
    const SolarGeometry<T>& geometry;
    const SolarControls& controls;
    Gemm<T> gemm;
    AngularProduct<T> product_scratch;
    RayleighProduct<T> rayleigh_scratch;
    std::vector<LayerOptics<Real>> layers;
    std::vector<CellWeights<Real>> weights;
    std::vector<Real> field, diffuse, beam, exits, matrix, orders;
    Real matrix_g{};
    bool matrix_ready = false;

    SolarColumn(const SolarGeometry<T>& g, const SolarControls& c, Index layer_count, Gemm<T> blas)
        : geometry(g), controls(c), gemm(blas), orders(c.order + 1) {
        const Index cells = g.mu.empty() ? 0 : product(layer_count, c.subdivisions);
        const Index size = product(cells, g.mu.size());
        if (cells > std::numeric_limits<int>::max())
            throw std::invalid_argument("scattering cells exceed BLAS dimensions");
        layers.reserve(layer_count);
        weights.reserve(product(cells, g.unique_mu.size()));
        field.resize(size);
        diffuse.resize(size);
        beam.resize(product(layer_count, g.mu.size()));
        exits.resize(g.mu.size());
        matrix.resize(g.cosine.size());
    }

    Real load(const ColumnPoint& s, Index layer_count) {
        Real total{};
        layers.clear();
        for (Index l = 0; l < layer_count; ++l) {
            const Real ray = s.read<Real>(1, l), dust = s.read<Real>(3, l);
            const Real g = s.read<Real>(4, l);
            AerosolPhase<Real> phase(g, fd::zero(dust) ? 0 : controls.moments);
            const Real tau = s.read<Real>(0, l) + ray + s.read<Real>(2, l) - dust * phase.forward;
            total += tau;
            const T n = T(controls.subdivisions);
            layers.push_back({tau/n, ray/n, dust*(T(1)-phase.forward)/n, std::move(phase)});
        }
        return total;
    }

    void prepare(T irradiance) {
        const Index dirs = geometry.mu.size(), n = controls.subdivisions;
        const Index cells = layers.size() * n;
        Real above{};
        weights.clear();
        for (Index c = cells; c-- > 0;) {
            const auto& layer = layers[c/n];
            const Real top = -above / geometry.mu0;
            above += layer.depth;
            const Real bottom = -above / geometry.mu0;
            for (auto it = geometry.unique_mu.rbegin(); it != geometry.unique_mu.rend(); ++it)
                weights.emplace_back(layer.depth, top, bottom, *it);
            if (c % n != 0) continue;
            for (Index d = 0; d < dirs; ++d) {
                const Real particle = fd::zero(layer.dust) ? Real{} : layer.dust * layer.phase(geometry.beam_cosine[d]);
                beam[(c/n)*dirs+d] = irradiance / T(4*pi) * (layer.ray * geometry.ray_beam[d] + particle);
            }
        }
        std::reverse(weights.begin(), weights.end());
    }

    const CellWeights<Real>& transfer(Index cell, Index direction) const {
        return weights[cell * geometry.unique_mu.size() + geometry.zenith_index[direction]];
    }

    void sweep(Real boundary, bool scattering, bool direct_beam, bool retain) {
        const Index dirs = geometry.mu.size(), n = controls.subdivisions;
        const Index cells = weights.size() / geometry.unique_mu.size();
        for (Index d = 0; d < dirs; ++d) {
            const bool up = geometry.mu[d] > 0;
            Real ray = up ? boundary : Real{};
            for (Index j = 0; j < cells; ++j) {
                const Index cell = up ? j : cells-1-j;
                const Index i = cell*dirs+d;
                const auto& w = transfer(cell, d);
                const Real source = scattering ? diffuse[i] : Real{};
                const Real sun = direct_beam ? beam[(cell/n)*dirs+d] : Real{};
                if (retain) field[i] = ray*w.half_trans + source*w.half_diffuse + sun*w.half_beam;
                ray = ray*w.trans + source*w.diffuse + sun*w.beam;
            }
            exits[d] = ray;
        }
    }

    void redistribute_rayleigh() {
        const Index dirs = geometry.mu.size(), n = controls.subdivisions;
        if (std::none_of(layers.begin(), layers.end(), [](const auto& l) { return !fd::zero(l.ray); })) {
            std::fill(diffuse.begin(), diffuse.end(), Real{});
            return;
        }
        const ProductShape shape{static_cast<int>(layers.size()*n), static_cast<int>(dirs-1),
                                 static_cast<int>(dirs), static_cast<int>(dirs)};
        rayleigh_scratch.apply(gemm, shape, field.data(), geometry.incoming.data(),
                              geometry.outgoing.data(), diffuse.data());
        for (Index l = 0; l < static_cast<Index>(layers.size()); ++l)
            for (Index i = l*n*dirs; i < (l+1)*n*dirs; ++i) diffuse[i] *= layers[l].ray;
    }

    void aerosol_matrix(const AerosolPhase<Real>& phase) {
        if (matrix_ready && fd::identical(matrix_g, phase.g)) return;
        const Index dirs = geometry.mu.size();
        for (Index j = 0; j < dirs-1; ++j)
            for (Index d = 0; d < dirs; ++d)
                matrix[j*dirs+d] = geometry.weight[j] * phase(geometry.cosine[j*dirs+d]);
        bool seeded = false;
        if constexpr (!std::is_floating_point_v<Real>) seeded = phase.g.tangent != 0;
        product_scratch.split_phase(matrix, seeded);
        matrix_g = phase.g;
        matrix_ready = true;
    }

    void redistribute() {
        redistribute_rayleigh();
        const Index dirs = geometry.mu.size(), n = controls.subdivisions;
        const ProductShape product_shape{static_cast<int>(n), static_cast<int>(dirs-1),
                                        static_cast<int>(dirs), static_cast<int>(dirs)};
        for (Index l = 0; l < static_cast<Index>(layers.size()); ++l) {
            const auto& layer = layers[l];
            const Index offset = l*n*dirs;
            const auto* previous = field.data() + offset;
            auto* source = diffuse.data() + offset;
            if (fd::zero(layer.dust)) continue;
            aerosol_matrix(layer.phase);
            product_scratch.apply(gemm, product_shape, previous, matrix.data(), source, layer.dust);
        }
    }

    Real reflect(Real reflectance, bool retain, Real total) {
        using std::exp;
        if (fd::zero(reflectance)) return exits.back();
        const Index dirs = geometry.mu.size();
        const Index cells = weights.size() / geometry.unique_mu.size();
        Real flux{};
        for (Index d = 0; d < dirs-1; ++d)
            if (geometry.mu[d] < 0) flux += (-geometry.mu[d] * geometry.weight[d]) * exits[d];
        const Real surface = T(4) * reflectance * flux;
        if (retain) for (Index d = 0; d < dirs-1; ++d) {
            if (geometry.mu[d] < 0) continue;
            Real ray = surface;
            for (Index c = 0; c < cells; ++c) {
                const Index i = c*dirs+d;
                const auto& w = transfer(c, d);
                field[i] += ray*w.half_trans;
                ray *= w.trans;
            }
        }
        return exits.back() + surface * exp(-total / geometry.muv);
    }

    void evaluate(const ColumnPoint& sample, Index layer_count) {
        using std::exp;
        std::fill(orders.begin(), orders.end(), Real{});
        const Real total = load(sample, layer_count);
        const Real rho = sample.read<Real>(6);
        const T irradiance = sample.read<T>(5);
        const T projection = irradiance * (geometry.mu0 / T(pi));
        const T airmass = T(1) / geometry.mu0 + T(1) / geometry.muv;
        orders[0] = fd::exp_product_scaled(total, -airmass, std::array<Real, 2>{projection, rho});
        if (weights.capacity() == 0 || std::none_of(layers.begin(), layers.end(), [](const auto& l) {
            return !fd::zero(l.ray) || !fd::zero(l.dust);
        })) return;
        prepare(irradiance);
        sweep(projection * rho * exp(-total / geometry.mu0), false, false, true);
        for (Index j = 1; j <= controls.order; ++j) {
            redistribute();
            const bool retain = j < controls.order;
            sweep(Real{}, true, j == 1, retain);
            orders[j] = reflect(rho, retain, total);
        }
    }
};

template<class Real>
void write_orders(const std::vector<Real>& orders, const SpectrumWriter<Scalar<Real>>& out, Index p, Index k,
                  bool diagnostic) {
    Real total{};
    for (Index j = 0; j < static_cast<Index>(orders.size()); ++j) {
        const Real value = orders[j];
        // Always check every order, even if the caller asks for only the sum.
        if (fd::primal(value) < 0)
            throw std::invalid_argument("Delta-M produced negative order radiance; refine or disable Delta-M");
        if (!fd::finite(value)) throw std::invalid_argument("scattering order radiance must be finite");
        if (diagnostic) out.write(j, p, k, value);
        else total += value;
    }
    if (!diagnostic) out.write(0, p, k, total);
}

inline auto solar_column(const py::tuple& entries, Index width, Index layers, Index points,
                         const Vector& angles, py::handle quadrature,
                         const std::array<Index, 3>& controls, bool diagnostic) {
    const SolarControls c{controls[0], controls[1], controls[2]};
    if (c.order < 0 || c.order == PY_SSIZE_T_MAX || c.subdivisions < 1 || c.moments < 0 || c.moments == 1)
        throw std::invalid_argument("native solar controls outside supported bounds");
    product(c.order+1, 1);
    const auto q = checked_rule(quadrature, 4);
    const Index angular = q.shape[0];
    if (c.subdivisions > std::numeric_limits<int>::max() || angular >= std::numeric_limits<int>::max())
        throw std::invalid_argument("scattering quadrature exceeds BLAS dimensions");
    return dispatch(entries, [&](auto scalar) {
        using T = decltype(scalar);
        const Field optional_layer{{layers, points}, Field::optional};
        const auto b = inputs<T, 7>(entries, width, {Field{{layers, points}}, optional_layer,
            optional_layer, optional_layer, optional_layer, Field{{points}, Field::fixed}, Field{{points}}});
        const bool aerosol = !entries[3].is_none();
        if (aerosol != !entries[2].is_none() || aerosol != !entries[4].is_none())
            throw std::invalid_argument("native transfer needs all or none of the aerosol fields");
        const auto blas_owner = angular ? py::module_::import("scipy.linalg.cython_blas") : py::module_{};
        const auto gemm = angular ? scipy_gemm<T>(blas_owner) : nullptr;
        return spectrum<T>(points, diagnostic ? c.order+1 : 1, width, !diagnostic, [&](auto real, auto out) {
            const SolarGeometry<T> g(angles, static_cast<const double*>(q.ptr), angular, aerosol);
            SolarColumn<decltype(real)> model(g, c, layers, gemm);
            for (Index k = 0; k < std::max(Index(1), width); ++k) for (Index p = 0; p < points; ++p) {
                model.evaluate({b,p,points,k}, layers);
                write_orders(model.orders, out, p, k, diagnostic);
            }
        });
    });
}
}
