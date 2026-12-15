# Orsia Inverse

Before collecting data, check which parameter changes a proposed instrument can distinguish. Once you have measurements, use the same sensitivities and noise model to estimate the parameters. Start with [selected reads or pixels](../orsia-observations/README.md#band-placement-resampling-and-selection) and keep their order in every prediction and on both axes of the covariance.

## Can two bands separate reflection from absorption?

Consider a synthetic spectrum with a flat surface reflectance `r` and an absorption depth `t`. Divide each radiance by the known radiance for a perfectly reflecting surface without absorption. In this example, the continuum gives `r` and the absorption band gives `r * exp(-t)`. Both measurements and parameters are dimensionless.

![The absorption band alone permits different reflectances and depths. The continuum fixes reflectance at 0.4. The absorption measurement of 0.2 then implies a transmission of 0.5.](two-bands.svg)

**Example: compare one band with two.** `predict` returns the two values and their Jacobian. Each row describes one band. The columns give derivatives with respect to reflectance and depth, in that order. Both bands have independent errors with a standard deviation of 0.01. The scales 0.1 and 1 define the size of the changes to compare.

```python
import numpy as np
from orsia_foundations.covariance import Covariance
from orsia_inverse.information import local_information
from orsia_inverse.model import StateParameter


def predict(state):
    r, t = state
    transmission = np.exp(-t)
    values = np.array([r, r * transmission], dtype=np.float64)
    jacobian = np.array([[1, 0], [transmission, -r * transmission]], dtype=np.float64)
    return values, jacobian


parameters = (StateParameter("1", 0.1, lower=0, upper=1), StateParameter("1", 1, lower=0))
initial = np.array([0.3, 0.5], dtype=np.float64)
_, jacobian = predict(initial)
for rows in (jacobian[1:], jacobian):
    noise = Covariance.from_variances(np.full(len(rows), 0.01**2, dtype=np.float64))
    info = local_information(rows, noise, parameters, min_correlation_eigenvalue_ratio=0)
    if isinstance(info, str):
        raise ValueError(info)
    print(info.rank)  # 1 with absorption alone, 2 with both bands
```

With one band, a brighter surface can compensate for stronger absorption. Adding the continuum gives a second independent constraint at the reference state. Rank counts singular values above both rank thresholds after scaling by the parameter scales and whitening with the noise covariance. Inspect `singular_values` as well: a weak direction can count towards rank. Multiply the components of each column of `retained_directions` by the parameter scales to recover physical changes.

`local_information` needs no observed values. Empty rows or a covariance that cannot be whitened give a reason instead of a rank. The calculation ignores bounds and describes local sensitivity under the assumed noise model.

## Check the measurement covariance

For a nonempty selection, call [`Covariance.whitening`](../orsia-foundations/README.md#covariance-and-signed-bias) on the measurement covariance with the same `min_correlation_eigenvalue_ratio` you plan to use for `fit_state`. Whitening transforms the measurement errors to have identity covariance. The ratio of the smallest to the largest eigenvalue of the correlation matrix must exceed the threshold. A threshold of zero still excludes singular covariance.

On success, `whitening` returns a whitening operator. On failure, it returns a reason string. `fit_state` performs the same check and returns a `FitRejection` with that reason before calling the predictor if whitening fails.

- For `singular_covariance` or `ill_conditioned_covariance`, check for zero variances and redundant or nearly redundant measurements. If you change the selection, apply it in the same order to the observations, predictions, Jacobian rows and both covariance axes.
- For `whitening_unavailable`, check the covariance representation. Whitening a projected covariance supports at most 512 output coordinates.

## Retrieve reflectance and depth

**Example: fit the two measurements.** Continue with the predictor, initial state and parameters above. Give `fit_state` the actual covariance for the selected measurements. Here both measurements have the same noise as in the design calculation.

```python
from orsia_inverse.fit import FitRejection, fit_state

observed = np.array([0.4, 0.2], dtype=np.float64)
covariance = Covariance.from_variances(np.full(2, 0.01**2, dtype=np.float64))
fit = fit_state(
    observed, predict, covariance, parameters, initial,
    state_step_tolerance=1e-10, cost_change_tolerance=1e-10, gradient_tolerance=1e-10,
    max_evaluations=100, min_correlation_eigenvalue_ratio=0,
)
if isinstance(fit, FitRejection):
    raise RuntimeError(fit.reason)
print(fit.state.round(4))  # [0.4    0.6931]
np.testing.assert_allclose(fit.state, [0.4, np.log(2)])
```

The observed transmission is `0.2 / 0.4 = 0.5`, so the depth is `-log(0.5)`. In a noisy fit, inspect `residual` (prediction minus observation), `active_bounds` and `reason` before interpreting the state.

`fit_state` starts at `initial` and adjusts the scaled parameters within their bounds to minimize the squared whitened residuals and any quadratic prior penalty. Keep the covariance and measurement rows fixed. The fit checks the step, cost change and gradient against the supplied tolerances. The evaluation budget includes failed predictions. If values or derivatives are unavailable, return `None` from the predictor. The fit stops with `initial_unpredictable` or `trial_unpredictable`.

At the fitted state, `data_rank` counts the directions constrained by the scaled, whitened measurement Jacobian. `augmented_rank` includes the prior rows. If only `augmented_rank` reaches the number of parameters, the prior supplies constraints that the measurements alone lack.

Even after convergence, `gauss_newton_covariance` and `observation_gain` are both `None` if the augmented Jacobian lacks full column rank, any bound is active or the numerical calculation of these diagnostics fails.

When available, `gauss_newton_covariance` is the inverse local Gauss-Newton curvature including the prior. The `observation_gain` matrix `G` describes how the fitted state responds to a small change in measurements with covariance `C`. The contribution of measurement noise is `G C Gᵀ`, which can differ from the inverse curvature. These are local diagnostics, not a guarantee of accuracy near the limits of the predictor domain.

## Solve a prepared sparse problem

Use `orsia_inverse.fit.solve_sparse` if your evaluator already returns a NumPy residual vector and a Jacobian in `scipy.sparse.csr_array` format. Include any weighting and prior terms in both outputs. Keep the residual rows fixed and order the columns like the state. Use `float64` for the residual, Jacobian, initial state and bounds. The solver returns a `SparseFitSolution` or `FitRejection` without computing the rank, covariance or gain diagnostics of `fit_state`.

## Fit local and shared parameters

Use `orsia_inverse.blocks.fit_blocks` when several groups share a parameter. For example, give two surface points separate reflectances and a common atmospheric depth. Order the state as `(r_a, r_b, t)` and use `state_columns=(0, 2)` and `(1, 2)` so each predictor receives its own `(r, t)` pair.

Create a `BlockProblem` with one `MeasurementBlock` per group. Each block needs its own fixed covariance. Use separate blocks only when the measurement errors have zero cross-covariance between groups. If groups share noisy inputs, model the joint covariance instead.

`fit_blocks` returns a `BlockFitSolution` or a `BlockFitRejection`. Both report `stop_reason` and `evaluations`. The evaluation budget counts joint evaluations, including a failed attempt. Only a solution provides `state` in physical units, `cost` and `active_bounds`.

On rejection, `failed_block_id` identifies the block whose whitening or prediction failed. It is `None` for other failures. If whitening fails, the fit stops before calling any predictors. If a predictor returns `None`, the fit stops without dropping rows and reports `initial_unpredictable` at the first evaluation or `trial_unpredictable` at a later evaluation.

By default, predictors run sequentially. With a caller-owned thread executor, predictors must support concurrent calls. `max_in_flight` limits the number of submitted blocks awaiting assembly. The fit assembles results and reports failures in block order.

## Consolidate correlated estimates

Use `orsia_inverse.consolidation.consolidate_estimates` when each local estimate measures one state coordinate directly and you want to penalize differences between coordinates. Include correlations from shared measurements. A sparse factor or [projected covariance](../orsia-foundations/README.md#covariance-and-signed-bias) can represent those correlations.

Supply the finite vector `estimates` (`y`), its centered covariance `C` and a CSR `penalty` matrix `R` with one column per estimate in the same order. Select valid cells, express estimates and covariance in the same coordinates and scale each penalty row to give a dimensionless residual. The fit has no bounds. It minimizes half the sum of the squared correction in the covariance metric and `||R x||²`. If `C` is singular, the correction must lie in its range.

Inspect `state` in the input order and units. Compare `data_cost`, the cost of changing the estimates, with `penalty_cost`, the cost of the remaining differences. If the estimates already satisfy all penalty rows, they stay unchanged. Check `iterations` and `relative_residual` for convergence. If the result fails the `relative_tolerance` check (default `1e-10`) within `max_iterations` (default 1000), the function raises `numpy.linalg.LinAlgError` without returning a solution.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
