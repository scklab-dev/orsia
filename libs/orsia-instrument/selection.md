# Select measured or planned components

Your application chooses the bands, required groups and quality thresholds. Instrument applies the same rules to [Level 1B measurements](README.md#process-an-acquisition) and to planned components. The selection preserves the requested order for every quantity used by [Inverse](../orsia-inverse/README.md). Separate passes keep their own responses.

![Select observed components for retrieval or planned components for a performance study. Both paths apply the same analysis rules and preserve request order.](diagrams/measurement-paths.svg)

Import the selection functions and types from [`orsia_instrument.selection`](src/orsia_instrument/selection.py).

## Select Level 1B components

Call `select_measurements(product, rules=rules)` with an [`L1B`](src/orsia_instrument/products.py). Each measurement describes one scene element and cycle. It contains an ordered list of components, including placeholders for losses. An external product must supply a response for every valid component. For images without a response, use [Geometry](../orsia-geometry/README.md#regrid-a-geolocated-image) for grid operations.

By default, the function returns all valid components in measurement order, then component order. To specify a subset or a different order, pass `positions` as the second argument. Use distinct zero-based indices into `product.values`, as a sequence of Python integers or a one-dimensional NumPy `intp` array. Invalid indices raise `ValueError`.

### Apply analysis rules

Pass `SelectionRules` to restrict the request. The application supplies the labels and thresholds. The selection records the first failed condition for each requested position, in the order below.

| Condition | Admission rule | Exclusion reason |
| --- | --- | --- |
| Product status | The component has status `VALID`. | `invalid_component` |
| `elements` | The scene address belongs to the specified set of tuples. | `element` |
| `cycles` | The cycle start matches a specified elapsed time in seconds. | `cycle` |
| `labels` | The component label belongs to the specified set. | `label` |
| `require_closed` | The acquisition watermark has reached the cycle end. | `open_cycle` |
| `require_complete` | Every component is valid and the instrument coverage condition holds. | `incomplete_measurement` |
| `min_common_coverage` | The common fraction for the full measurement reaches the threshold. | `common_coverage` |
| `min_coverage` | The component fraction reaches the threshold. | `coverage` |
| `required` | Each required label has at least one surviving row in this measurement. | `missing_required` |

Use `frozenset` for each set. Omitted filters impose no restriction. An active coverage threshold must be in [0, 1] and includes equality. Unknown coverage fails that test. The common fraction comes from the full measurement. Individual fractions cannot establish how much area a subset of bands shares.

`labels` determines which components to return. `required` excludes the entire measurement when the group is incomplete. If you specify both sets, `labels` must include `required`. A required label outside `positions` cannot satisfy the group. The group check uses the measurement index, even when two measurements have the same element and cycle.

For the [two-cell test](tests/test_selection.py), the first cell has valid bands `a` and `b`. Only `a` is valid in the second cell. Selecting `a` returns both cells. Requiring both bands returns the first cell. With no filters, the result contains three radiances. A closed cycle can still lack a band, and an open cycle can already contain all the required bands.

### Inspect the result

A `MeasurementSelection` contains `y`, a read-only float64 radiance vector. `space` gives its physical quantity and unit. `positions` maps the vector back to the product. Each entry of `rows` gives the original `measurement_index`, `component_index`, `measurement` and `component`. Use the measurement for the scene element and cycle and the component for its label, coverage and optional `wavenumber_m_inv` in inverse metres.

`excluded_positions`, `excluded_status` and `excluded_reasons` describe the excluded rows in request order. A valid status with an exclusion reason identifies an analysis decision. If no row survives, `SelectionRejection` carries the same diagnostics. Its `reason` distinguishes an empty position request (`empty_request`), an entirely invalid request (`no_valid_value`) and rules that removed every valid row (`filtered_out`).

## Compare predictions and errors

Call `selected.response.predict(field)` to get predictions and `PredictionStatus` codes in the order of `y`. Optional prediction positions index the selected vector. Check the returned codes before fitting: the model can lack a prediction for a valid observation. `selected.response.source` retains the full operator. Use `source_positions` on the selected response to locate its original rows. Keep the borrowed operator and its configuration fixed.

`selected.errors` contains the selected [joint errors](README.md#joint-errors). The selection takes the signed bias and each named signal effect at the retained positions. It selects the same positions on both axes of the residual covariance. Coordinate biases and source effects stay on their original support axes. `signed_bias` is the estimate minus the reference in product units. Selection leaves `y` unchanged.

`selected.errors.covariance` gives the dense residual plus the outer product of each named signal effect, in squared product units. Unknown entries remain `NaN`. An unknown variance makes its row and column unknown. If the entire residual is absent, the total is `None`. The named effects remain available in `selected.errors.sources`.

`selected.covariance` constructs a `Covariance` only when all entries are known. Otherwise it returns `None`. Check [conditioning](../orsia-inverse/README.md#check-the-measurement-covariance) before using a complete covariance in a fit.

## Predict performance before acquisition

For any mounted instrument, [assess the predicted acquisition](README.md#predict-an-observation) to obtain `measurements` and `selection` directly. Each planned component lists its contributing `read_ids` in command order.

For a manually specified study, describe the proposed axis as a tuple of `PlannedMeasurement` objects. For each `PlannedComponent`, specify the label and any assumed loss, coverage or spectral coordinate. The default status is `VALID`. Include every planned position so the Jacobian and noise model share the full axis.

Call `select_components(measurements, positions, rules=rules)` with the same rules as for retrieval. The function returns a `ComponentSelection` or a `SelectionRejection` without requiring observed radiances. It also accepts `product.measurements` for a study on delivered support.

Use `selection.select_jacobian(jacobian)` on a float32 or float64 matrix with one row per full-axis component and one column per parameter. The result copies the selected rows in request order and preserves precision, units and parameter order. Use `selection.select_errors(errors)` on the full `JointErrors` to obtain the matching noise model. Both methods also work on `MeasurementSelection`. A mismatched component count raises `ValueError`. The caller must ensure the original order and units agree.

The [two-pass integration test](../../tests/test_l1b_retrieval.py) compares local information with a direct calculation and fits a known state with correlated errors.

### Check coverage of a ground line

**Example: ground coverage common to all eight filters.** In the [simulated Toulouse scan](../../notebooks/era5_hitran_instrument_responses.ipynb), each detector row carries a different filter. Two adjacent ground lines, A and B, each measure 50 m along track and 100 m across track. A single footprint can intersect both lines.

For each band, the notebook takes the union of its [read footprints](../orsia-geometry/README.md#aggregate-by-footprint-overlap) up to the current frame. It intersects all eight unions with each line and divides the common area by the line's 5,000 m². The full simulation gives these cumulative coverage fractions:

| Frames | Mosaic reads | A in all eight bands | B in all eight bands |
| --- | ---: | ---: | ---: |
| 1 to 7 | 26 | 0.00% | 0.00% |
| 1 to 8 | 30 | 100.00% | 25.00% |
| 1 to 9 | 32 | 100.00% | 100.00% |

![Cumulative coverage in the simulated Toulouse scan. All eight bands first overlap in frame 8, covering A and the western 25.00% of B. By frame 9 the common area spans both lines to the precision shown.](diagrams/toulouse-coverage.svg)

Frame 8 supplies the first reads from row 0. Their footprints cover A and extend about 12.5 m into B, where the other seven bands already overlap. Frame 9 covers the rest of B to the precision shown. This calculation measures geometric coverage. The retrieval also needs valid measurements in the required bands.

[Orsia libraries](../../README.md#libraries)
