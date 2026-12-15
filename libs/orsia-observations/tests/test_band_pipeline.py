"""Verify native and imported bands use one fixed operator for all available quantities."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import numpy as np
import pytest
from observation_read_support import reads
from scipy.sparse import csr_array

from orsia_foundations.covariance import Covariance
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.radiometry import PredictionStatus
from orsia_foundations.timebase import OpticalWindows, TemporalSupports
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_geometry.sampling import Bilinear, Nearest, SamplingStatus, TargetToSourceMap
from orsia_instrument.bands import BandImage, _assemble_band
from orsia_instrument.measure import ErrorAssumption, MeasurementErrors, compose_response
from orsia_instrument.placement import ImagePlacement, ReadPlacement
from orsia_instrument.reads import MeasurementStatus, ReadFlag, ReadSensitivity
from orsia_observations.coaddition import coadd, coadd_coefficients
from orsia_observations.selection import MeasurementSelection, select_measurements
from orsia_observations.spatial import resample


def doubles(x):
    return np.array(x, dtype=np.float64)


def codes(x):
    return np.array(x, dtype=np.uint8)


@dataclass
class Response:
    space: MeasurementSpace
    domain: Any
    calls: list
    fail_at: int = -1

    def predict(self, field, positions=None):
        indices = np.arange(self.domain.size, dtype=np.intp) if positions is None else positions
        self.calls.append(indices.tolist())
        missing = indices == self.fail_at
        return np.where(missing, np.nan, 3.0 + indices), codes(
            np.where(missing, PredictionStatus.MISSING_FIELD, PredictionStatus.VALID)
        )


def test_signed_composition_distinguishes_cancellation_from_undefined_row():
    source = MeasurementSpace(("read",), (3,), "radiance", "unit")
    target = MeasurementSpace(("position",), (5,), "radiance", "unit")
    response = Response(source, np.array([True, True, False]), [], fail_at=1)
    # Row 0 has duplicate terms that cancel on a fixed unavailable input. Row 1
    # needs an unavailable input. Row 2 is signed and later loses one prediction.
    matrix = csr_array(
        (doubles([1, -1, 5, 2, -1, 4]), [2, 2, 2, 0, 1, 0], [0, 2, 3, 5, 6]), shape=(4, 3)
    )
    r = compose_response(((source, response),), target, matrix, output_positions=[4, 0, 2, 1])
    assert r is not None
    matrix.data[:] = 99
    np.testing.assert_array_equal(r.domain, [False, True, True, False, True])
    values, status = r.predict(cast(Any, None), [4, 3, 2, 1, 0])
    np.testing.assert_array_equal(values, [0, np.nan, np.nan, 12, np.nan])
    np.testing.assert_array_equal(status, [0, 1, 4, 0, 1])
    assert response.calls == [[0, 1]]
    assert (
        compose_response(((source, None),), target, doubles([[1, 0, 0]]), output_positions=[2])
        is None
    )
    constant = compose_response(
        (), target, np.zeros((1, 0), dtype=np.float64), output_positions=[3]
    )
    assert constant is not None and constant.predict(cast(Any, None))[0][3] == 0


@pytest.mark.parametrize(
    "issue",
    ["shape", "code", "nonfinite_weights", "input_alignment", "invalid_bias", "assumptions"],
)
def test_response_and_error_contract_rejects_misaligned_inputs(issue):
    a = MeasurementSpace(("read",), (1,), "radiance", "unit")
    b = MeasurementSpace(("row", "column"), (1, 1), "radiance", "unit")
    response = Response(a, np.array([True]), [])
    with pytest.raises(ValueError):
        match issue:
            case "shape":
                compose_response(((a, response),), b, doubles([[1, 2]]))
            case "code":

                class Bad(Response):
                    def predict(self, field, positions=None):
                        return doubles([3]), codes([255])

                r = compose_response(((a, Bad(a, response.domain, [])),), b, doubles([[1]]))
                assert r is not None
                r.predict(cast(Any, None))
            case "nonfinite_weights":
                compose_response(((a, response),), b, doubles([[np.inf]]))
            case "input_alignment":
                compose_response(((b, response),), b, doubles([[1]]))
            case "invalid_bias":
                MeasurementErrors(a, doubles([np.nan]))
            case _:
                MeasurementErrors(a, assumptions=cast(Any, {"fixed"}))


def test_native_placement_preserves_absent_read_and_propagates_through_reordered_remap():
    raw = reads()
    t = replace(raw.timing, windows=OpticalWindows(raw.timing.accumulation_bounds_s[:, None, :]))
    assert raw.sensitivity is not None
    sensitivity = replace(raw.sensitivity, timing=t)
    flags = raw.flags.copy()
    flags[0] = ReadFlag.SUSPECT
    joint = doubles(
        [[6, 1, 1, 2, 0], [1, 6, 0, 0, 0], [1, 0, 6, 1, 0], [2, 0, 1, 6, 0], [0, 0, 0, 0, 6]]
    )
    requests = []

    def covariance(indices):
        requests.append(indices.tolist())
        return Covariance.from_matrix(joint[np.ix_(indices, indices)])

    @dataclass(kw_only=True)
    class NativeResponse(Response):
        sensitivity: ReadSensitivity

    r = NativeResponse(sensitivity.space, np.ones(5, dtype=np.bool_), [], sensitivity=sensitivity)
    native = replace(
        raw,
        timing=t,
        sensitivity=sensitivity,
        flags=flags,
        response=r,
        native_bias=doubles([1, 2, 3, 4, 5]),
        covariance_provider=covariance,
    )
    placement = ImagePlacement((2, 3))
    ids = np.array([3, 0, 1, -1, 2, 4], dtype=np.intp)
    band = _assemble_band(native, placement, ids)
    assert isinstance(band.temporal_support, ReadPlacement) and band.temporal_support.timing is t
    ids[:] = 0
    np.testing.assert_array_equal(band.temporal_support.read_indices, [3, 0, 1, -1, 2, 4])
    np.testing.assert_array_equal(band.status_rc, [[6, 0, 1], [13, 0, 2]])
    assert band.response is not None and band.response.domain[2] and not band.response.domain[3]
    target = ImagePlacement((1, 4), RasterGrid("EPSG:4326", (1, 0.1, 5, 0, -1, 1), (1, 4)))
    coords = doubles([[[0, 0.5], [1, 1], [0, 1.5], [np.nan, np.nan]]])
    mapping = TargetToSourceMap(coords, codes([[0, 0, 0, 2]]), placement.shape_rc)
    sampled = resample(band, target=target, interpolator=Bilinear(mapping))
    assert sampled.coverage is None
    result = sampled.band
    assert result.placement is target and result.values_rc.dtype == np.float64
    np.testing.assert_array_equal(result.values_rc, [[1.5, -1, np.nan, np.nan]])
    np.testing.assert_array_equal(
        result.status_rc, [[MeasurementStatus.INCOMPLETE_SUPPORT, 0, 11, 10]]
    )
    np.testing.assert_array_equal(result.flags_rc, [[ReadFlag.SUSPECT, 0, 0, 0]])
    temporal = result.temporal_support
    assert isinstance(temporal, TemporalSupports)
    np.testing.assert_array_equal(temporal.epoch_index, [0, 0, -1, -1])
    np.testing.assert_array_equal(temporal.bounds_s, [[0, 1], [3, 4], [2, 3]])
    selected = select_measurements(result, [3, 1, 0, 2])
    assert isinstance(selected, MeasurementSelection)
    assert selected.error_assumptions == frozenset(ErrorAssumption)
    assert selected.covariance is not None and requests == [[0, 2, 3]]
    assert selected.response is not None
    np.testing.assert_array_equal(selected.response.predict(cast(Any, None))[0], [5, 4.5])
    np.testing.assert_array_equal(selected.y, [-1, 1.5])
    np.testing.assert_array_equal(selected.signed_bias, [3, 2.5])
    np.testing.assert_array_equal(selected.covariance.to_dense(max_bytes=32), [[6, 1], [1, 4]])
    assert result.errors is not None and result.errors.covariance_provider is not None
    assert result.errors.covariance_provider([3]) is None


def _imported_band():
    return BandImage(
        np.array([[1, np.nan, 8]], dtype=np.float32),
        np.array([[True, False, True]]),
        np.full((1, 3), ReadFlag.SUSPECT, dtype=np.uint32),
        codes([[0, 1, 0]]),
        ImagePlacement((1, 3)),
    )


def test_linear_resampling_preserves_incomplete_support_on_contributing_rows():
    band = replace(
        _imported_band(),
        status_rc=codes(
            [
                [
                    MeasurementStatus.INCOMPLETE_SUPPORT,
                    MeasurementStatus.MISSING_READ,
                    MeasurementStatus.VALID,
                ]
            ]
        ),
    )
    coords = doubles([[[0, 0], [0, 2]]])
    mapping = TargetToSourceMap(coords, codes([[0, 0]]), band.placement.shape_rc)
    mapped = resample(band, target=ImagePlacement((1, 2)), interpolator=Nearest(mapping)).band
    np.testing.assert_array_equal(mapped.values_rc, [[1, 8]])
    np.testing.assert_array_equal(mapped.valid_rc, [[True, True]])
    np.testing.assert_array_equal(
        mapped.status_rc, [[MeasurementStatus.INCOMPLETE_SUPPORT, MeasurementStatus.VALID]]
    )


def test_imported_band_with_third_party_interpolator_keeps_partial_value_and_drops_capabilities():
    band = _imported_band()
    target = ImagePlacement((1, 2))

    class Derived:
        source_shape = (1, 3)
        target_shape = (1, 2)

        def evaluate(self, rows):
            assert rows == slice(0, 1)
            return np.array([[1.25, np.nan]], dtype=np.float32), codes([5, 7])

    class CustomMethod:
        def prepare(self, source, /, *, admit, source_grid, target_grid):
            assert source is band.values_rc and admit.tolist() == [[False, False, True]]
            assert source_grid is band.placement.grid and target_grid is target.grid
            return Derived()

    mapped = resample(
        band,
        target=target,
        interpolator=CustomMethod(),
        source_admit_rc=np.array([[False, True, True]]),
    ).band
    assert mapped.placement is target and mapped.values_rc.dtype == np.float32
    assert mapped.response is None and mapped.errors is None and mapped.temporal_support is None
    np.testing.assert_array_equal(mapped.flags_rc, [[0, 0]])
    np.testing.assert_array_equal(mapped.status_rc, [[6, 7]])
    selection = select_measurements(mapped)
    assert isinstance(selection, MeasurementSelection)
    np.testing.assert_array_equal(selection.y, [1.25])


def test_linear_operator_requires_the_same_admission_as_values():
    band = _imported_band()
    target = ImagePlacement((1, 1))

    class Bad:
        source_shape = (1, 3)
        target_shape = (1, 1)

        def prepare(self, source, /, *, admit, source_grid, target_grid):
            return self

        def evaluate(self, rows):
            return np.array([[5]], dtype=np.float32), codes([SamplingStatus.OK])

        def coefficients(self, rows):
            return csr_array(doubles([[0, 1, 0]]))

    with pytest.raises(ValueError, match="admitted contributors"):
        resample(band, target=target, interpolator=Bad())
    coords = doubles([[[0, 2]]])
    map_rc = TargetToSourceMap(coords, codes([[0]]), band.placement.shape_rc)
    valid = resample(band, target=target, interpolator=Nearest(map_rc)).band
    assert valid.temporal_support is None and valid.values_rc[0, 0] == 8


def test_temporal_support_distinguishes_gaps_empty_and_different_epochs():
    band = _imported_band()
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=1)
    support = TemporalSupports(
        doubles([[0, 1]]),
        np.array([0, 0, 0, 1], dtype=np.intp),
        (t0, t1),
        np.array([0, -1, 1], dtype=np.intp),
    )
    band = replace(
        band,
        temporal_support=support,
        valid_rc=np.ones((1, 3), dtype=np.bool_),
        values_rc=np.ones((1, 3), dtype=np.float32),
    )
    coords = doubles([[[0, 0], [0, 0.5], [0, 2]]])
    map_rc = TargetToSourceMap(coords, codes([[0, 0, 0]]), (1, 3))
    result = resample(band, target=band.placement, interpolator=Bilinear(map_rc)).band
    s = result.temporal_support
    assert isinstance(s, TemporalSupports)
    np.testing.assert_array_equal(s.epoch_index, [0, -1, 1])
    np.testing.assert_array_equal(s.offsets, [0, 0, 0, 1])
    mixed = replace(
        band, temporal_support=replace(support, epoch_index=np.array([0, 1, 1], dtype=np.intp))
    )
    with pytest.raises(ValueError, match="share a UTC epoch"):
        resample(mixed, target=band.placement, interpolator=Bilinear(map_rc))


def test_coaddition_works_at_fixed_placement_and_requests_joint_error_columns():
    p = ImagePlacement((1, 3), RasterGrid("EPSG:4326", (1, 0, 0, 0, 1, 0), (1, 3)))
    a = replace(_imported_band(), placement=p)
    b = replace(
        a,
        values_rc=doubles([[5, 6, 40]]),
        valid_rc=np.ones(p.shape_rc, dtype=np.bool_),
        status_rc=codes([[MeasurementStatus.INCOMPLETE_SUPPORT, 0, 0]]),
    )
    calls = []
    joint = np.eye(6, dtype=np.float64) * 2
    joint[0, 3] = joint[3, 0] = 1

    def covariance(columns):
        calls.append(columns.tolist())
        return Covariance.from_matrix(joint[np.ix_(columns, columns)])

    cov_a = MeasurementErrors(
        a.space,
        doubles([1, 2, 3]),
        lambda cols: Covariance.from_variances(np.ones(len(cols), dtype=np.float64)),
    )
    a = replace(a, errors=cov_a, response=Response(a.space, np.ones(3, dtype=np.bool_), []))
    b = replace(b, errors=MeasurementErrors(b.space, doubles([5, 6, 7])))
    inputs = ((a, 1.0), (b, doubles([[3, 2, 0]])))
    no_joint = coadd(inputs)
    s = select_measurements(no_joint, [0, 2])
    assert isinstance(s, MeasurementSelection) and s.covariance is None
    only_a = select_measurements(no_joint, [2])
    assert isinstance(only_a, MeasurementSelection) and only_a.covariance is not None
    result = coadd(inputs, covariance_provider=covariance)
    assert result.placement is p and result.values_rc.dtype == np.float64
    np.testing.assert_array_equal(result.values_rc, [[4, 6, 8]])
    np.testing.assert_array_equal(result.status_rc, [[6, 0, 0]])
    assert result.response is not None and result.response.domain.tolist() == [False, False, True]
    selected = select_measurements(result, [2, 0])
    assert isinstance(selected, MeasurementSelection) and selected.covariance is not None
    assert calls == [[0, 2, 3]]
    np.testing.assert_array_equal(selected.covariance.to_dense(max_bytes=32), [[2, 0], [0, 1.625]])
    np.testing.assert_array_equal(selected.signed_bias, [3, 4])
    weighted = coadd_coefficients(p, tuple((band.valid_rc, w) for band, w in inputs), slice(0, 1))
    np.testing.assert_array_equal(
        weighted.toarray(), [[0.25, 0, 0, 0.75, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0]]
    )


def test_coaddition_rejects_distinct_placements_and_accepts_explicit_exclusion():
    a = _imported_band()
    same_shape = replace(a, placement=ImagePlacement(a.placement.shape_rc))
    with pytest.raises(ValueError, match="same placement"):
        coadd(((a, 1), (same_shape, 1)))
    with pytest.raises(ValueError, match="band identifier"):
        coadd(((replace(a, band_id="clear"), 1), (replace(a, band_id="dim"), 1)))
    with pytest.raises(ValueError, match="requires at least one"):
        coadd(())
    for weight in (-1, float("nan"), doubles([[3, -1, 2]])):
        with pytest.raises(ValueError, match="weights"):
            coadd(((a, weight),))
    result = coadd(((a, 0.0),))
    assert not result.valid_rc.any() and result.values_rc.dtype == np.float32
    np.testing.assert_array_equal(result.status_rc, [[5, 5, 5]])


def test_band_boundary_rejects_wrong_placement_and_indices():
    p = ImagePlacement((1, 3))
    for indices in ([0, 1], [0, 0, 1], [-2, 0, 1], [5, 0, 1]):
        with pytest.raises(ValueError):
            _assemble_band(reads(), p, np.array(indices, dtype=np.intp))
    with pytest.raises(ValueError, match="grid shape"):
        ImagePlacement((1, 2), RasterGrid("EPSG:4326", (1, 0, 0, 0, 1, 0), (1, 3)))
    with pytest.raises(ValueError, match="placement shape"):
        replace(_imported_band(), placement=ImagePlacement((2, 3)))
