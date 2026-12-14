#pragma once
#include "buffers.h"

namespace orsia::radiative {
// SciPy's Cython GEMM API exposes the LP64 BLAS wrappers. Keep its module
// alive in the caller until all detached calls return.
template<class T> using Gemm = void (*)(char*, char*, int*, int*, int*, T*, T*, int*,
                       T*, int*, T*, T*, int*);

template<class T> Gemm<T> scipy_gemm(const py::module_& owner) {
    const char* name = std::is_same_v<T, float> ? "sgemm" : "dgemm";
    auto capsule = owner.attr("__pyx_capi__")[name].cast<py::capsule>();
    return reinterpret_cast<Gemm<T>>(capsule.get_pointer());
}

struct ProductShape { int cells, incoming, outgoing, field_stride; };

// Row-major (cell, incoming) x (incoming, outgoing). The BLAS sees the
// transposed equation, with the observer omitted from the incident field.
template<class T>
void angular_product(Gemm<T> gemm, ProductShape shape, const T* field,
                            const T* phase, T* result, T beta = T(0)) {
    auto [cells, incoming, outgoing, stride] = shape;
    char n = 'N';
    T one = T(1);
    gemm(&n, &n, &outgoing, &cells, &incoming, &one, const_cast<T*>(phase), &outgoing,
         const_cast<T*>(field), &stride, &beta, result, &outgoing);
}

template<class T>
struct AngularProduct {
    using Dual = fd::Dual<T>;
    std::vector<T> field_value, field_seed, phase_value, phase_seed, value, seed;

    void apply(Gemm<T> gemm, ProductShape shape, const T* field, const T* phase,
               T* source, T scale) {
        value.resize(Index(shape.cells)*shape.outgoing);
        angular_product(gemm, shape, field, phase, value.data());
        for (std::size_t i = 0; i < value.size(); ++i) source[i] += scale*value[i];
    }

    void apply(Gemm<T> gemm, ProductShape shape, const Dual* field, const Dual*,
               Dual* source, Dual scale) {
        const Index field_size = Index(shape.cells) * shape.field_stride;
        split(field, field_size, field_value, field_seed);
        value.resize(Index(shape.cells)*shape.outgoing);
        seed.resize(value.size());
        angular_product(gemm, shape, field_value.data(), phase_value.data(), value.data());
        angular_product(gemm, shape, field_seed.data(), phase_value.data(), seed.data());
        if (!phase_seed.empty())
            angular_product(gemm, shape, field_value.data(), phase_seed.data(), seed.data(), T(1));
        for (std::size_t i = 0; i < value.size(); ++i)
            source[i] += scale * Dual{value[i], seed[i]};
    }

    void split_phase(const std::vector<Dual>& phase, bool seeded) {
        if (seeded) split(phase.data(), phase.size(), phase_value, phase_seed);
        else {
            phase_value.resize(phase.size());
            phase_seed.clear();
            std::transform(phase.begin(), phase.end(), phase_value.begin(), [](Dual x) { return x.value; });
        }
    }

    void split_phase(const std::vector<T>&, bool) {}

    static void split(const Dual* values, Index size, std::vector<T>& value,
                      std::vector<T>& seed) {
        value.resize(size);
        seed.resize(size);
        for (Index i = 0; i < size; ++i) {
            value[i] = values[i].value;
            seed[i] = values[i].tangent;
        }
    }
};
// The seven weighted Cartesian moments of 1 + (v·w)^2 are much smaller
// than a dense Rayleigh phase matrix. Both products share the same BLAS path
// for the primal and for a direction of the incident field.
template<class T>
struct RayleighProduct {
    using Dual = fd::Dual<T>;
    std::vector<T> field_value, field_seed, moments, output_value, output_seed;

    void sample(Gemm<T> gemm, ProductShape shape, const T* field,
                const T* incoming, const T* outgoing, T* result) {
        moments.resize(Index(shape.cells)*7);
        angular_product(gemm, {shape.cells, shape.incoming, 7, shape.field_stride},
                        field, incoming, moments.data());
        angular_product(gemm, {shape.cells, 7, shape.outgoing, 7}, moments.data(), outgoing, result);
    }

    void apply(Gemm<T> gemm, ProductShape shape, const T* field, const T* incoming,
               const T* outgoing, T* result) {
        sample(gemm, shape, field, incoming, outgoing, result);
    }

    void apply(Gemm<T> gemm, ProductShape shape, const Dual* field, const T* incoming,
               const T* outgoing, Dual* result) {
        AngularProduct<T>::split(field, Index(shape.cells)*shape.field_stride, field_value, field_seed);
        const Index size = Index(shape.cells)*shape.outgoing;
        output_value.resize(size);
        output_seed.resize(size);
        sample(gemm, shape, field_value.data(), incoming, outgoing, output_value.data());
        sample(gemm, shape, field_seed.data(), incoming, outgoing, output_seed.data());
        for (Index i = 0; i < size; ++i) result[i] = {output_value[i], output_seed[i]};
    }
};

}
