"""Verify native band placement and signed instrument responses."""

from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
import pytest
from observation_read_support import reads
from scipy.sparse import csr_array

from orsia_foundations.covariance import Covariance
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.radiometry import PredictionStatus
from orsia_foundations.timebase import OpticalWindows
from orsia_geometry.remap.grids.affine import RasterGrid
from orsia_instrument.acquisition.reads import ReadFlag, ReadSensitivity
from orsia_instrument.imaging.bands import BandImage, _assemble_band
from orsia_instrument.imaging.placement import ImagePlacement, ReadPlacement
from orsia_instrument.measure import MeasurementErrors, compose_response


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


def test_native_placement_preserves_absent_read_and_reorders_errors():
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
    assert band.errors is not None and band.errors.covariance_provider is not None
    covariance_block = band.errors.covariance_provider([4, 1])
    assert covariance_block is not None and requests == [[0, 2]]
    np.testing.assert_array_equal(covariance_block.to_dense(max_bytes=32), [[6, 1], [1, 6]])
    assert band.errors.covariance_provider([3]) is None


def _imported_band():
    return BandImage(
        np.array([[1, np.nan, 8]], dtype=np.float32),
        np.array([[True, False, True]]),
        np.full((1, 3), ReadFlag.SUSPECT, dtype=np.uint32),
        codes([[0, 1, 0]]),
        ImagePlacement((1, 3)),
    )


def test_band_boundary_rejects_wrong_placement_and_indices():
    p = ImagePlacement((1, 3))
    for indices in ([0, 1], [0, 0, 1], [-2, 0, 1], [5, 0, 1]):
        with pytest.raises(ValueError):
            _assemble_band(reads(), p, np.array(indices, dtype=np.intp))
    with pytest.raises(ValueError, match="grid shape"):
        ImagePlacement((1, 2), RasterGrid("EPSG:4326", (1, 0, 0, 0, 1, 0), (1, 3)))
    with pytest.raises(ValueError, match="placement shape"):
        replace(_imported_band(), placement=ImagePlacement((2, 3)))
