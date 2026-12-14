# Orsia Inverse

`orsia_inverse.information.local_information` computes the information provided by a set of measurements at a reference state, without needing observed values. Supply the Jacobian in physical units, a covariance aligned with its rows, and one `StateParameter` per column. Each parameter declares the unit and scale of a physical change.

The result reports the data precision before truncation, the singular values of the whitened and scaled Jacobian, and the rank and directions above the supplied threshold. The directions are in scaled state coordinates. Multiply each component by its parameter scale to express a perturbation in physical coordinates. If no rows are supplied or the covariance cannot be whitened, the function returns a reason instead of a rank. The precision and directions quantify information about the reference state under the supplied covariance, not mission accuracy.

`orsia_inverse.fit.fit_state` adjusts the state with fixed covariance, optional bounds and a quadratic prior. The predictor supplies the values and their physical-state Jacobian on the same measurement rows throughout the fit. SciPy's trust-region reflective solver (`least_squares`, `method="trf"`) controls the steps and can move the starting point slightly inside a bound. If the predictor returns `None`, the fit stops with `initial_unpredictable` at the first evaluation or `trial_unpredictable` at a later evaluation. The budget counts predictor calls, including the failed call.

For a full-rank interior solution, `gauss_newton_covariance` is the inverse local curvature including the prior, and `observation_gain` describes the response to a perturbation of the measurements. The contribution of measurement noise is `G C Gᵀ`, which can differ from the inverse curvature. These are local diagnostics, not a guarantee of accuracy near the limits of the predictor domain.

## Fit local and shared parameters

`orsia_inverse.blocks.fit_blocks` fits a `BlockProblem` with one `MeasurementBlock` per group of observations. Each predictor receives the physical coordinates selected by `state_columns`, in that order. Reuse an index to share a coordinate across blocks. Each block retains a snapshot of its observations and uses the same fixed covariance to whiten the residual and Jacobian at every evaluation. The fit assumes zero cross-covariance between blocks. It assembles the scaled derivatives and optional prior rows in a sparse Jacobian and calls `solve_sparse`.

`fit_blocks` returns a `BlockFitSolution` or a `BlockFitRejection`. Both report `stop_reason` and `evaluations`. The evaluation budget counts joint evaluations, including a failed attempt. Only a solution provides `state` in physical units, `cost` and `active_bounds`.

On rejection, `failed_block_id` identifies the block whose whitening or prediction failed. It is `None` for other failures. If whitening fails, the fit stops before calling any predictors. If a predictor returns `None`, the fit stops without dropping rows and reports `initial_unpredictable` at the first evaluation or `trial_unpredictable` at a later evaluation.

By default, predictors run sequentially. With a caller-owned thread executor, predictors must support concurrent calls. `max_in_flight` limits the number of submitted blocks awaiting assembly. The fit assembles results and reports failures in block order.

`orsia_inverse.fit.solve_sparse` minimizes a prepared sum of squares. Supply a callback that returns the residual vector and its CSR Jacobian together, plus the initial state and bounds in the same solver coordinates. The caller establishes the scaling and the residual construction, including any whitening and prior terms. The solver uses trust-region reflective steps with LSMR, except for a single coordinate, which uses an exact one-column solve. The result reports the converged state, cost, active bounds and stopping criterion, or a rejection without a state. The sparse solve does not compute rank or uncertainty diagnostics.

## Consolidate correlated estimates

Use `orsia_inverse.consolidation.consolidate_estimates` when each local estimate directly measures one state coordinate. A single `MeasurementBlock` with N estimates and N coordinates reserves N² Jacobian entries, even for an identity predictor. Consolidation instead applies the supplied `Covariance` to vectors. Use a sparse factor or a projected covariance to avoid a dense covariance allocation.

Supply the finite vector `estimates` (`y`), its centered covariance `C` and a CSR `penalty` matrix `R` with one column per estimate in the same order. The application selects valid cells, transforms the estimates and covariance to the same coordinates and scales each penalty row to give a dimensionless residual. The fit has no bounds. It minimizes half the sum of the squared correction in the covariance metric and `||R x||²`. If `C` is singular, the correction must lie in its range.

The solver starts conjugate gradients at zero and solves `(I + R C Rᵀ) z = R y` on the penalty rows. With `g = Rᵀ z`, it computes `state = y - C g`, `data_cost = gᵀ C g / 2` and `penalty_cost = ||R state||² / 2`. The result reports the iteration count and `relative_residual = ||R state - z|| / ||R y||`. When `R y` is zero, the state stays at `y` and the relative residual is zero. The solver allows up to `max_iterations` steps (default 1000). If the recomputed relative residual exceeds `relative_tolerance` (default `1e-10`), it raises `numpy.linalg.LinAlgError` without returning a solution.
