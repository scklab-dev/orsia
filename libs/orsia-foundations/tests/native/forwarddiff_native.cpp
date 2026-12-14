/* Standalone consumer of the installed public mathematical header. */
#include <orsia_foundations/forwarddiff.h>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace fd = orsia_foundations::forwarddiff;

template<class T> void evaluate(T input) {
    const fd::Dual<T> x(input, T(0.7)), y(T(1.2), T(-0.3));
    const fd::Dual<T> results[] = {
        x+y, x-y, x*y, x/y, -x, fd::exp(x), fd::expm1(x), fd::log(x),
        fd::log1p(x), fd::sqrt(x), fd::sin(x), fd::cos(x), fd::exprel(x),
        fd::sinc(x), fd::pow(x, T(2.5)), fd::exp_product(x, {y, x}),
        fd::weighted_exp_mean<T>({x, y}, {y, x})
    };
    for (const auto result : results)
        std::cout << result.value << ' ' << result.tangent << '\n';
}

int main() {
    const auto invalid_power = fd::pow(fd::Dual<double>{-2.0, 1.0}, 0.5);
    if (!std::isnan(invalid_power.value) || !std::isnan(invalid_power.tangent)) return 1;
    if (!std::isnan(fd::power_slope(-2.0, 0.5))) return 1;
    const auto scaled_cube = fd::pow(fd::Dual<double>{1e-200, 1e300}, 3.0);
    if (!(std::abs(scaled_cube.tangent / 3e-100 - 1.0) < 1e-14)) return 1;

    std::cout << std::setprecision(17);
    evaluate<float>(0.3f);
    evaluate<double>(0.3);
}
