# Orsia Registration

Find where a pixel in a reference image falls in a second, moving image. Estimate a translation, affine map or homography. Use the resulting **reference-to-moving** map to [sample the moving image on the reference grid](../orsia-geometry/README.md#sample-using-a-reference-to-source-pixel-map).

![The same feature appears at row 10, column 12 in the reference image and row 12, column 9 in the moving image. The displacement is two rows down and three columns left.](diagrams/pixel-map.svg)

- **Already have point pairs?** [Fit a translation](#fit-a-translation-from-existing-point-pairs) and inspect the inlier mask.
- **Have two images?** [Refine a translation](#refine-a-coarse-translation-to-subpixel-precision), [match masked crops](#register-masked-crops-through-point-correspondences) or [fit an affine map](#estimate-an-affine-map-from-two-images). Check the [method limits](#method-selection) against your masks and scene texture.

## Pixel coordinates

Each `ImageView` takes a nonempty 2D NumPy array (`float32` or `float64`) and a boolean validity mask of the same shape. The view stores read-only copies. Valid samples must be finite; a mask can exclude finite samples as well as missing values.

Coordinates are in **`(row, column)` order, in pixels**. Each view has its own origin at the centre of pixel `(0, 0)`. The two views can have different shapes and crop origins, but the built-in translation methods require the same pixel scale and axis orientation. A translation of `(2, -3)` maps reference `(10, 12)` to moving `(12, 9)`. `Affine` takes a `(2, 3)` matrix (`linear` columns followed by the offset), and `Homography` takes a homogeneous `(3, 3)` matrix, both in row-column order. Use `Affine.from_translation(offset_rc)` for a translation.

## Examples

Run each example independently with `orsia-registration` installed. The search limits and thresholds apply to these synthetic images. For a fit that returns `FitRejection`, inspect `reason` and `detail` before deciding whether to change the search or reject the alignment.

### Fit a translation from existing point pairs

Construct a `PointCorrespondences` object from two aligned `(N, 2)` arrays, `reference_rc` and `moving_rc`. Matching rows give the `(row, column)` pixel coordinates of the same point in each view. Pass the object to `RobustTranslation.fit`. The fitter tests the observed moving-minus-reference displacements for consensus. Here three pairs agree on `(2, -3)`. The fourth is an outlier and is excluded from the fit.

```python
import numpy as np

from orsia_registration import FitRejection, PointCorrespondences, RobustTranslation

reference_rc = np.array([[5, 7], [10, 18], [21, 30], [23, 25]], dtype=np.float64)
moving_rc = np.array([[7, 4], [12, 15], [23, 27], [31, 40]], dtype=np.float64)
pairs = PointCorrespondences(reference_rc=reference_rc, moving_rc=moving_rc)
fit = RobustTranslation(inlier_radius=0.25, min_inliers=3).fit(pairs)
if isinstance(fit, FitRejection):
    raise RuntimeError(f"{fit.reason}: {fit.detail}")

np.testing.assert_array_equal(fit.estimate.transform(np.zeros(2, dtype=np.float64)), [2, -3])
np.testing.assert_array_equal(fit.inliers, [True, True, True, False])
pixel = np.array([10, 12], dtype=np.float64)
print(fit.estimate.transform(pixel))  # [12.  9.]
```

The map tells you where to read the moving image for each reference pixel. A positive row displacement looks farther down the moving image. Reversing the sign would sample the wrong side of the feature.

### Refine a coarse translation to subpixel precision

Create a reference image by sampling a moving image at a known fractional displacement. `NormalizedCrossCorrelation` finds an integer seed, and `PhotometricTranslation` refines it locally. `RegistrationSequence` runs both methods on the original views. The final estimate is the full reference-to-moving map.

```python
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from orsia_registration import (
    FitRejection,
    ImageView,
    NormalizedCrossCorrelation,
    PhotometricTranslation,
    RegistrationSequence,
)

moving = gaussian_filter(np.random.default_rng(17).normal(size=(45, 46)), 1.3)
expected = np.array([1.28, -0.38], dtype=np.float64)
moving_rc = np.indices(moving.shape, dtype=np.float64) + expected[:, None, None]
reference = map_coordinates(moving, moving_rc, order=1, cval=np.nan, prefilter=False)
reference_view = ImageView(reference, np.isfinite(reference))
moving_view = ImageView(moving, np.isfinite(moving))

method = RegistrationSequence(
    (
        NormalizedCrossCorrelation(search_radius=4, min_overlap=400, min_score=0.8, peak_margin=0.05),
        PhotometricTranslation(search_radius=0.9, min_overlap=400),
    )
)
result = method.estimate(reference_view, moving_view)
if isinstance(result, FitRejection):
    raise RuntimeError(f"{result.reason}: {result.detail}")

p = np.array([10.0, 12.0], dtype=np.float64)
np.testing.assert_allclose(result.transform(p), [11.28, 11.62], rtol=0, atol=1e-6)
assert result.covariance is None
```

### Register masked crops through point correspondences

The crops start at `(4, 8)` and `(2, 11)` in the source image, so the expected translation is `(4 - 2, 8 - 11) = (2, -3)`. `ShiTomasi` selects reference corners, `WindowCorrelation` matches windows around those corners, and `RobustTranslation` fits a common displacement to the accepted pairs. The coarse stage predicts where to centre each local search. The moving crop also has a different intensity scale and offset and contains a masked region.

```python
import numpy as np

from orsia_registration import (
    CorrespondenceCoregistration,
    FitRejection,
    ImageView,
    NormalizedCrossCorrelation,
    RobustTranslation,
    ShiTomasi,
    WindowCorrelation,
)

scene = np.random.default_rng(4).normal(size=(36, 48))
reference = scene[4:28, 8:40]
moving = 2 * scene[2:34, 11:43] + 7
moving[10:12, 11:17] = np.nan
reference_view = ImageView(reference, np.isfinite(reference))
moving_view = ImageView(moving, np.isfinite(moving))
coarse = NormalizedCrossCorrelation(
    search_radius=5, min_overlap=250, min_score=0.8, peak_margin=0.05
).estimate(reference_view, moving_view)
if isinstance(coarse, FitRejection):
    raise RuntimeError(f"{coarse.reason}: {coarse.detail}")

method = CorrespondenceCoregistration(
    selector=ShiTomasi(radius=2, tile_size=7, min_eigenvalue=0.003),
    matcher=WindowCorrelation(
        radius=3,
        correlation=NormalizedCrossCorrelation(
            search_radius=2, min_overlap=36, min_score=0.8, peak_margin=0.04
        ),
        subpixel=False,
    ),
    estimator=RobustTranslation(inlier_radius=0.25, min_inliers=3),
)
result = method.estimate(reference_view, moving_view, initial=coarse)
if isinstance(result, FitRejection):
    raise RuntimeError(f"{result.reason}: {result.detail}")
np.testing.assert_array_equal(result.transform(np.zeros(2, dtype=np.float64)), [2, -3])
```

### Estimate an affine map from two images

Use `PhaseCorrelation` on equal-shaped views with complete coverage or sparse isolated defects. Here the reference and moving views each have an isolated invalid pixel. Phase correlation fills those pixels only for the translation seed. Shi–Tomasi and pyramidal Lucas–Kanade find point pairs in the original masked views, and `RobustAffine` fits the complete map from those pairs. Use `RobustHomography` instead when the scene supports a projective model. This example checks the affine fit on control coordinates that were not passed to the fitter.

```python
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from orsia_registration import (
    Affine,
    CorrespondenceCoregistration,
    FitRejection,
    ImageView,
    PhaseCorrelation,
    PyramidalLucasKanade,
    RegistrationSequence,
    RobustAffine,
    ShiTomasi,
)

moving = gaussian_filter(np.random.default_rng(18).normal(size=(124, 132)), 1.45)
expected = Affine(np.array([[1.003, 0.009, 8.4], [-0.01, 0.999, -6.4]], dtype=np.float64))
rc = np.moveaxis(np.indices(moving.shape, dtype=np.float64), 0, -1)
reference = map_coordinates(moving, np.moveaxis(expected(rc), -1, 0), order=1)
reference[27, 63] = np.nan
moving[60, 25] = np.nan

method = RegistrationSequence(
    (
        PhaseCorrelation(upsample_factor=10),
        CorrespondenceCoregistration(
            selector=ShiTomasi(radius=2, tile_size=10, min_eigenvalue=0.00005),
            matcher=PyramidalLucasKanade(radius=5, levels=2, search_radius=1.4, cycle_tolerance=0.35),
            estimator=RobustAffine(inlier_radius=0.3, min_inliers=12, rng=np.random.default_rng(19)),
        ),
    )
)
fit = method.estimate(
    ImageView(reference, np.isfinite(reference)), ImageView(moving, np.isfinite(moving))
)
if isinstance(fit, FitRejection):
    raise RuntimeError(f"{fit.reason}: {fit.detail}")
control_rc = np.array([[22, 25], [40, 100], [65, 81], [99, 22]], dtype=np.float64)
assert fit.support.contains(control_rc).all()
np.testing.assert_allclose(fit.transform(control_rc), expected(control_rc), rtol=0, atol=0.14)
```

## Method selection

| Entry point | Use when | How it obtains the result |
| --- | --- | --- |
| `PhaseCorrelation` | You need a global integer or subpixel seed on equal-shaped views with complete coverage or sparse isolated defects. | Find a peak in the phase-only cross-power spectrum. The principal FFT lag can be ambiguous for periodic texture, weak texture or limited overlap. |
| `NormalizedCrossCorrelation` | You need a bounded integer search, including for dead columns, holes, swath edges or views of different shapes. | Score integer shifts using only overlapping valid pixel pairs. Return the strongest admissible shift when it clears the score and peak-separation thresholds. |
| `PhotometricTranslation` | You have a nearby translation and need a subpixel estimate from compatible image intensities. | Minimize squared differences between reference values and bilinear moving samples over fixed valid support. The fit can include a gain and offset. Add the fitted correction to the seed. |
| `CorrespondenceCoregistration` | You want to estimate from local matches distributed across the reference view. | Select candidates, match them in the moving view, and pass the resulting absolute coordinate pairs to a fitter. Return the fitter's full estimate. |
| `RobustAffine.fit` / `RobustHomography.fit` | You need a geometric map from point pairs with possible outliers. | Use RANSAC with a forward reprojection radius in moving pixels and refit the consensus. Pass an explicit NumPy generator; the fit advances it. |
| `RobustTranslation.fit` | You already have matched points, with or without localization covariance. | Select a consensus of moving-minus-reference displacements. Estimate the translation by averaging the inlier displacements or by generalized least squares when pair covariance is supplied. |

`PhaseCorrelation` accepts up to 1% invalid pixels per view, rounded down, with one isolated defect allowed on smaller grids. Each view needs valid pixels. Invalid pixels cannot touch, even diagonally. The method fills eligible defects for the translation estimate only. Subsequent matching still uses the original masks.

For a mask outside this rule, `PhaseCorrelation` raises `ValueError`. Choose `NormalizedCrossCorrelation` explicitly; the phase method does not switch estimators. Consider the bounded search for smooth cropped scenes too: crop edges can dominate the unfiltered phase calculation even on fully valid views. Validate the translation seed on representative scenes before operational use.

For local matches, use `ShiTomasi` to select corners across the reference view. `WindowCorrelation` compares windows around each corner and can refine the correlation peak. `PyramidalLucasKanade` assumes unchanged photometry. It checks each match by tracking the point back to the reference view. Set `cycle_tolerance` to the largest acceptable return distance in pixels.

## Use an estimate or handle a rejection

Call `method.estimate(reference, moving)` for a complete map or a `FitRejection`. Supply `initial` only if the method accepts a starting estimate. `PhaseCorrelation` raises `ValueError` for any `initial` other than `None`.

`RegistrationSequence` passes each successful estimate to the next method on the original views. If you use `PhaseCorrelation`, put it first and omit `initial` when calling the sequence. A rejected refinement ends the sequence. Decide explicitly whether the coarse result is usable.

If you need to inspect individual matches, call the fitter’s `fit` method on `PointCorrespondences`. A successful fit returns `estimate` and `inliers` in pair order. `CorrespondenceCoregistration.estimate` returns only the estimate on success.

## Support and uncertainty

Check geometric support with `estimate.support.contains(reference_rc)` before using the map. `PixelBounds` expresses a rectangular extent. It does not encode mask holes, and it does not guarantee that the moving image's interpolation stencil is valid. Check sampling validity separately when you resample.

Optional `TransformLinearization` holds the coordinate Jacobian, ordered fitted-parameter names and units, and any covariance in that basis. `TransformEstimate.covariance` gives direct access to that covariance. Translation methods fit only `(delta_row, delta_column)`, so their covariance, when available, is `(2, 2)` in pixel² even though the map is affine. `None` means unknown uncertainty. Each stage reports its own covariance; it never inherits the seed’s.

- `RobustAffine` and `RobustHomography` report geometry and inliers, not a parameter linearization or covariance. A returned inlier belongs to the selected consensus and satisfies the reprojection radius under the returned map. The support is the bounding rectangle of the retained reference points; an estimated homography with a pole in that rectangle is rejected.
- `PhaseCorrelation`, `NormalizedCrossCorrelation`, `WindowCorrelation` and `PyramidalLucasKanade` do not infer covariance from their scores or matches.
- `PhotometricTranslation` reports linearized covariance when you supply `residual_sigma` under a fixed model of independent and identically distributed (IID) intensity residuals and the result is more than `1e-6` pixels from an integer displacement on each axis. `residual_sigma` is the standard deviation of the residual between reference and modelled moving intensities. The linearized covariance describes a local fit; it does not measure the risk of other possible alignments.
- `RobustTranslation` can propagate supplied point covariance, including cross-pair terms in a dense matrix. `PointCorrespondences` accepts independent `(N, 4, 4)` blocks or one dense `(4N, 4N)` matrix; both use `(reference row, reference column, moving row, moving column)` order per pair. Without supplied covariance, `estimate_iid_covariance=True` explicitly models the retained displacements as independent and identically distributed; that estimate needs at least two inliers and is conditional on the consensus.

## Work views and native coordinates

`orsia_registration.views.prepare_view` applies a unit-step crop and an optional decimation to values and admission together. It returns the read-only view, the crop origin and the positive stride in native pixel coordinates. Supply both views' origins and strides to `native_estimate` after fitting. The returned estimate maps native reference positions to native moving positions. The reference domain follows the reference origin and stride. Moving coordinate derivatives scale by moving stride; the parameter covariance retains its original axes and units. A rejected estimate supplies no map. Sampling subsequently uses native admission, which may differ from the working-view mask.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
