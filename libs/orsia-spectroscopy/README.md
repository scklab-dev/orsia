# Orsia Spectroscopy

Calculate absorption cross sections at the pressure and temperature of each atmospheric layer. Use [line data](#evaluate-hitran-line-cross-sections) for individual molecular transitions. For water vapour, you can also calculate the [MT_CKD continuum](#evaluate-the-mt_ckd-43-water-continuum). Pass the results to [Orsia Radiative](../orsia-radiative/README.md#prepare-optical-depths-and-irradiance) to compute optical depths.

## How much of the line catalogue do you need?

A line centred outside the calculation grid can still contribute through its wings. Include enough catalogue coverage on both sides for the wing cutoff and the largest possible pressure shift.

![The example samples 999.5 to 1000.5 inverse centimetres. With a cutoff of 0.5 and no shift, line centres from 999 to 1001 must be covered.](line-coverage.svg)

**Example: compare the same line at two pressures.** Use a synthetic CO₂ line at 1000 cm⁻¹, no pressure shift and a Lorentz profile. The layers have the same temperature. Only the pressure changes. These illustrative line and partition values require no data file.

```python
import numpy as np
from orsia_foundations import GasSpecies, SpectralCoordinate, SpectralGrid
from orsia_spectroscopy import LineSpectroscopy, evaluate_line_cross_sections
from orsia_spectroscopy.references import PartitionFunctionTable, SpectralLineTable


def vector(*values):
    return np.array(values, dtype=np.float64)


lines = SpectralLineTable(
    molecule_id=2, isotopologue_id=1, coverage_cm1=(999.0, 1001.0),
    centre_cm1=vector(1000), strength_ref_cm_per_molecule=vector(2e-24),
    lower_energy_cm1=vector(120), air_hwhm_ref_cm1=vector(0.08),
    self_hwhm_ref_cm1=vector(0.16), temperature_exponent=vector(0.75),
    pressure_shift_ref_cm1=vector(0),
)
partition = PartitionFunctionTable(2, 1, vector(250, 310), vector(4, 10))
reference = LineSpectroscopy(GasSpecies("CO2"), (lines,), partition, 7.3e-26)  # kg
points = np.linspace(999.5, 1000.5, 101, dtype=np.float64)
grid = SpectralGrid(SpectralCoordinate.WAVENUMBER_CM1, points)
sigma = evaluate_line_cross_sections(
    reference, grid, pressure_pa=vector(101325, 50662.5), temperature_k=vector(296, 296),
    profile="lorentz", wing_cutoff_cm1=0.5, max_abs_pressure_shift_ref_cm1=0.0,
)
print(sigma.shape)  # (2, 101)
print(sigma[:, 50])  # about [7.96e-28, 1.59e-27] m²/molecule
```

At half the pressure the Lorentz half-width falls from 0.08 to 0.04 cm⁻¹. The line centre cross section doubles. This comparison concerns the peak at one wavenumber. To predict absorption, multiply each layer’s cross sections by its [gas amount in molecules/m²](../orsia-atmosphere/README.md).

## Use a local reference

Install `orsia-data[spectroscopy]`. [Select transitions](../orsia-data/README.md#spectral-lines-and-water-continuum) with `open_hitran` from `orsia_data.products.spectroscopy`. Declare the molecule, local isotopologue and verified interval of line centres. An empty selection within that interval is possible. A request outside the interval raises `MissingCapability`.

Combine disjoint line tables, a partition function and a molecular mass in kg for the same isotopologue. Use `read_partition_function_table` for a file or `sample_tips` with `orsia-data[tips]` for local HAPI tables. For a fixed layer table, use `read_cross_section_table` and check its [layer and grid alignment](../orsia-radiative/README.md#prepare-optics-before-transfer).

## Evaluate HITRAN line cross sections

Import `evaluate_line_cross_sections` from `orsia_spectroscopy`. Supply a `LineSpectroscopy`, a `float64` vacuum wavenumber `SpectralGrid` in cm⁻¹, and matching one-dimensional `float64` arrays for `pressure_pa` and `temperature_k` in Pa and K. The result is a `float64` array in `(layer, spectral_point)` order, in m² per whole-species molecule. Each reference represents one isotopologue; the result retains its tabulated natural-abundance weighting. Sum the selected isotopologue contributions to obtain a species cross section. Multiply by whole-species columns to obtain optical depth in a separate calculation.

The evaluator scales the strengths from 296 K with the supplied partition sums, lower-state populations and stimulated emission. It interpolates the partition sums linearly and requires their knots to cover 296 K and every requested temperature. To use TIPS, sample the selected version at the layer temperatures and 296 K for direct use of those values, or choose knots that resolve the partition sum over the requested range. Use the mass of the same isotopologue for Doppler broadening.

The default `profile="voigt"` combines Doppler and pressure broadening. Use `"doppler"` for the Gaussian component alone or `"lorentz"` for the pressure-broadened component alone. The reference pressure is 101325 Pa. The evaluator scales the tabulated shift by total pressure for all three profiles. `self_fraction` defaults to zero and can be a scalar or one value per layer. The evaluator treats the remaining pressure as air and uses the tabulated air temperature exponent for both air and self widths. Lorentz requires positive total pressure; Voigt reduces to Doppler at zero pressure. See [HITRAN units and definitions](https://hitran.org/docs/definitions-and-units/) and the [SciPy Voigt profile](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.voigt_profile.html).

The evaluator sums only contributions at or within `wing_cutoff_cm1` of each shifted centre, without renormalizing. Pad each sampled grid segment (`grid.intervals`) on both sides by `wing_cutoff_cm1 + max_abs_pressure_shift_ref_cm1 * max(pressure_pa) / 101325`. Independent physical grid coverage does not change this point-evaluation safeguard. Each padded interval, limited to nonnegative line-centre wavenumbers, must fit within a declared line database interval. `max_abs_pressure_shift_ref_cm1` must bound shifts at 101325 Pa for the source, including potentially contributing transitions outside the loaded interval. The evaluator checks the bound against loaded transitions. It rejects incomplete coverage and returns zero at covered points with no contributing transitions.

Use `line_convention="truncated"` (the default) for isolated lines alone. To combine H₂O lines with MT_CKD, choose `line_convention="mt_ckd_local"`, `wing_cutoff_cm1=25.0` and a Voigt or Lorentz profile. The [local line convention](https://hitran.org/mtckd/) removes the part of each line already represented in the continuum. Add that continuum once for the whole H₂O species, even if you have several isotopologues.

The evaluator samples isolated lines at grid points, without bin averaging. This approximation excludes line mixing, speed-dependent profiles, and broadening by foreign gases other than air. Use a grid that resolves the populated profiles for the intended calculation.

## Evaluate the MT_CKD 4.3 water continuum

Use `read_mt_ckd_water_continuum` from `orsia_data.products.spectroscopy` to load the native AER reference as a `WaterContinuumReference` with a temperature range you specify. For interval selection, call `open_mt_ckd` with the same temperature range. Its `water_continuum` method returns a `WaterContinuumReference`. The `wavenumbers_cm1` axis includes the extra knots required by `orsia_spectroscopy.continuum.continuum_window`. The application verifies and records the reference edition.

Pass the reference, a positive vacuum wavenumber `SpectralGrid` in cm⁻¹, and a nonempty `(layer,)` vector of supported temperatures in K to `evaluate_mt_ckd_water_continuum` from `orsia_spectroscopy`. Both `grid.points` and `temperature_k` must use `float64`, even when the atmospheric profile uses `float32`.

The function returns `(self_coefficients, foreign_coefficients)`, each in `(layer, spectral_point)` order and m⁵ per molecule squared. The foreign coefficients use the standard `for_absco_ref` table. The aerosol-influenced closure table is excluded.

Supply temperatures within the reference range. Wavenumber interpolation needs one extra knot on each side: every point must fall between the second and penultimate native knots, inclusively. For the native 4.3 table this limits positive queries to 19,990 cm⁻¹. The calculation rejects extrapolation and negative or nonfinite interpolated values.

The output coefficients contain no local pressure or humidity factors. Use the corresponding layer integrals of squared water density and of water times dry-air density to obtain optical depth. See [Atmosphere](../orsia-atmosphere/README.md#when-you-know-the-boundary-altitudes) and [Radiative](../orsia-radiative/README.md) for those steps.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
