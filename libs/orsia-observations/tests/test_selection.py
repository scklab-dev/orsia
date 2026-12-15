"""Exercise native row order through selected values, predictions and errors."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from observation_read_support import reads

from orsia_foundations.covariance import Covariance
from orsia_foundations.measurement import MeasurementSpace
from orsia_foundations.radiometry import PredictionStatus
from orsia_instrument.errors import JointErrors
from orsia_instrument.products import L1B, Measurement, RadianceComponent
from orsia_instrument.reads import MeasurementStatus
from orsia_observations.selection import (
    MeasurementSelection,
    SelectionRejection,
    select_measurements,
)


def test_select_valid_components_of_an_incomplete_external_l1b():
    unit = "W m^-2 sr^-1"

    class Response:
        space = MeasurementSpace(("component",), (3,), "radiance", unit)
        domain = np.array([True, False, True])

        def predict(self, field, positions=None):
            assert positions is not None
            return positions + 7.0, np.zeros(len(positions), dtype=np.uint8)

    measurement = Measurement(
        (0, 0),
        0.0,
        (
            RadianceComponent("a", 8.0, MeasurementStatus.VALID),
            RadianceComponent("b", np.nan, MeasurementStatus.MISSING_READ),
            RadianceComponent("c", 12.0, MeasurementStatus.VALID),
        ),
        True,
    )
    errors = JointErrors(
        np.array([1, np.nan, 3], dtype=np.float64),
        np.array([[4, np.nan, -1], [np.nan, np.nan, np.nan], [-1, np.nan, 9]], dtype=np.float64),
    )
    product = L1B((measurement,), unit, Response(), errors)
    selected = select_measurements(product, [2, 1, 0])
    assert isinstance(selected, MeasurementSelection)
    np.testing.assert_array_equal(selected.y, [12, 8])
    np.testing.assert_array_equal(selected.signed_bias, [3, 1])
    assert selected.covariance is not None and selected.response is not None
    np.testing.assert_array_equal(selected.covariance.to_dense(max_bytes=32), [[9, -1], [-1, 4]])
    np.testing.assert_array_equal(selected.response.predict(cast(Any, None))[0], [9, 7])
    assert selected.excluded_status.tolist() == [MeasurementStatus.MISSING_READ]
    assert selected.read_projection is None and not measurement.complete
    assert isinstance(select_measurements(product, [1]), SelectionRejection)


def test_select_applies_same_permutation_to_values_bias_covariance_and_response():
    src = reads()
    normalization = src.sensitivity
    assert normalization is not None
    root = np.arange(10, dtype=np.float64).reshape(5, 2)
    joint = root @ root.T
    covariance_calls, predictions = [], []

    def covariance(positions):
        covariance_calls.append(positions.tolist())
        return Covariance.from_matrix(joint[np.ix_(positions, positions)])

    class Response:
        space = MeasurementSpace(("read",), (5,), "radiance", "W m^-2 sr^-1 nm^-1")
        sensitivity = normalization
        domain = np.array([True, False, True, False, True])

        def predict(self, field, positions=None):
            assert positions is not None
            predictions.append(positions.tolist())
            valid = self.domain[positions]
            return np.where(valid, positions + 30.0, np.nan), np.where(
                valid, PredictionStatus.VALID, PredictionStatus.OUTSIDE_RESPONSE
            ).astype(np.uint8)

    p = replace(
        src,
        response=Response(),
        covariance_provider=covariance,
        native_bias=np.arange(5, dtype=np.float32) - 2,
    )
    selected = select_measurements(p, [4, 3, 0, 1, 2])
    assert isinstance(selected, MeasurementSelection)
    assert selected.space == MeasurementSpace(("read",), (3,), "radiance", "W m^-2 sr^-1 nm^-1")
    np.testing.assert_array_equal(selected.y, [0, 3, -1])
    np.testing.assert_array_equal(selected.positions, [3, 0, 2])
    np.testing.assert_array_equal(selected.excluded_positions, [4, 1])
    np.testing.assert_array_equal(
        selected.excluded_status, [MeasurementStatus.SATURATED, MeasurementStatus.MISSING_READ]
    )
    np.testing.assert_array_equal(selected.signed_bias, [1, -2, 0])
    assert covariance_calls == [[3, 0, 2]] and selected.covariance is not None
    np.testing.assert_array_equal(
        selected.covariance.to_dense(max_bytes=72), joint[np.ix_([3, 0, 2], [3, 0, 2])]
    )
    assert selected.response is not None
    np.testing.assert_array_equal(selected.response.domain, [False, True, True])
    values, status = selected.response.predict(cast(Any, None), [2, 0])
    assert predictions == [[2, 3]]
    np.testing.assert_array_equal(values, [32, np.nan])
    np.testing.assert_array_equal(
        status, [PredictionStatus.VALID, PredictionStatus.OUTSIDE_RESPONSE]
    )


def test_selection_distinguishes_empty_request_unusable_rows_and_missing_capabilities():
    p = reads()
    absent = select_measurements(p, [])
    assert isinstance(absent, SelectionRejection) and absent.reason == "empty_request"
    assert absent.excluded_positions.size == absent.excluded_status.size == 0
    unusable = select_measurements(p, [4, 1])
    assert isinstance(unusable, SelectionRejection) and unusable.reason == "no_valid_value"
    np.testing.assert_array_equal(unusable.excluded_positions, [4, 1])
    np.testing.assert_array_equal(
        unusable.excluded_status, [MeasurementStatus.SATURATED, MeasurementStatus.MISSING_READ]
    )
    assert not unusable.excluded_positions.flags.writeable
    assert not unusable.excluded_status.flags.writeable
    missing = select_measurements(replace(p, covariance_provider=lambda _: None))
    assert isinstance(missing, MeasurementSelection) and missing.y.size == 3
    assert missing.covariance is None and missing.response is None and missing.signed_bias is None
    for positions in ([2, 2], [5]):
        with pytest.raises(ValueError):
            select_measurements(p, positions)
    with pytest.raises(ValueError, match="covariance"):
        select_measurements(
            replace(
                p,
                covariance_provider=lambda _: Covariance.from_variances(
                    np.ones(1, dtype=np.float64)
                ),
            )
        )
