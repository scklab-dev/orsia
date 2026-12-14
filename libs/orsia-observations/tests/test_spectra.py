"""Check variable-length spectral profiles and physical port roles on selected reads."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from observation_read_support import reads

from orsia_foundations.covariance import Covariance
from orsia_foundations.grid import SpectralCoordinate, SpectralGrid
from orsia_foundations.measurement import MeasurementResponse, MeasurementSpace
from orsia_observations.measure import MeasurementErrors, compose_response, project_errors
from orsia_observations.selection import MeasurementSelection, select_measurements
from orsia_observations.spectra import (
    PhaseConventions,
    ReadSpectralCharacterization,
    ReadSpectralMetadata,
    port_difference_weights,
)


def vector(x):
    return np.array(x, dtype=np.float64)


def indices(x):
    return np.array(x, dtype=np.intp)


def characterization():
    nm, cm = SpectralCoordinate.WAVELENGTH_NM, SpectralCoordinate.WAVENUMBER_CM1
    grids = (SpectralGrid(nm, vector([460, 470])), SpectralGrid(cm, vector([20000, 20200, 20400])))
    return ReadSpectralCharacterization(
        vector([465, 470, 20100, 472, np.nan]),
        (nm, cm),
        indices([0, 0, 1, 0, -1]),
        grids,
        indices([0, -1, 1, 0, -1]),
        indices([0, 2, 2, 5, 7, 7]),
        np.array([0.1, 0.4, 0.2, 0.5, 0.3, 0.2, 0.9], dtype=np.float32),
    )


def test_metadata_follows_reordered_measurements_with_variable_profiles():
    product = reads()
    phase = PhaseConventions(
        (("fore", "aft"),),
        indices([0, 0, 0, 0, -1]),
        np.array([2, 2, 1, 1, 0], dtype=np.uint8),
        vector([-0.5, 0, 1, 0, np.nan]),
    )
    slit = vector([-0.01, 0.02, 0, np.nan, np.nan])
    spectra = ReadSpectralMetadata(
        product.timing, channels=characterization(), phase=phase, slit_position_m=slit
    )
    slit[0] = 9
    selected = select_measurements(product, [2, 1, 4, 3, 0], spectral_metadata=spectra)
    assert isinstance(selected, MeasurementSelection) and selected.spectral_metadata is spectra
    details, along_slit = (
        selected.spectral_metadata.channels,
        selected.spectral_metadata.slit_position_m,
    )
    assert details is not None and along_slit is not None
    pos = selected.positions
    np.testing.assert_array_equal(details.centers[pos], [20100, 472, 465])
    np.testing.assert_array_equal(along_slit[pos], [0, np.nan, -0.01])
    assert not along_slit.flags.writeable
    np.testing.assert_array_equal(details.centers[selected.excluded_positions], [470, np.nan])
    np.testing.assert_array_equal(phase.port[pos], [1, 1, 2])
    assert phase.arms[phase.arms_index[pos[-1]]] == ("fore", "aft")
    lengths = details.profile_offsets[pos + 1] - details.profile_offsets[pos]
    np.testing.assert_array_equal(lengths, [3, 2, 2])
    assert (
        details.relative_response.dtype == np.float32
        and not details.relative_response.flags.writeable
    )


def test_spectral_metadata_rejects_misaligned_schedule_and_invalid_coordinates():
    product = reads()
    with pytest.raises(ValueError, match="schedule"):
        select_measurements(product, spectral_metadata=ReadSpectralMetadata(reads().timing))
    shorter = product.timing.select(slice(1, None))
    with pytest.raises(ValueError, match="channel characterization"):
        ReadSpectralMetadata(shorter, channels=characterization())
    phase = PhaseConventions((), indices([-1]), np.zeros(1, dtype=np.uint8), vector([np.nan]))
    with pytest.raises(ValueError, match="phase conventions"):
        ReadSpectralMetadata(shorter, phase=phase)
    for path in (vector([0]), vector([0, 0, 0, np.inf, np.nan]), np.zeros(5, np.float32)):
        with pytest.raises(ValueError, match="signed_opd_m"):
            ReadSpectralMetadata(product.timing, signed_opd_m=cast(Any, path))
    with pytest.raises(ValueError, match="Littrow wavenumbers"):
        ReadSpectralMetadata(product.timing, littrow_wavenumber_m_inv=vector([1, 2, 0, 4, np.nan]))


def test_port_difference_uses_roles_and_shared_errors_without_filling_missing_ports():
    product = reads()
    spectra = ReadSpectralMetadata(
        product.timing,
        phase=PhaseConventions(
            (("first", "second"),),
            indices([0, 0, 0, 0, -1]),
            np.array([2, 1, 1, 1, 0], dtype=np.uint8),
            vector([0, 0, 0, 0, np.nan]),
        ),
    )
    pairs = indices([[0, 2], [1, 0], [3, 0], [4, 0]])
    weights, rows = port_difference_weights(product, spectra, pairs)
    np.testing.assert_array_equal(rows, [0, 2])
    np.testing.assert_array_equal(weights @ product.values, [-4, -3])
    swapped, _ = port_difference_weights(product, spectra, pairs[:, ::-1])
    np.testing.assert_array_equal(swapped.toarray(), weights.toarray())

    source = MeasurementSpace(("read",), (5,), product.quantity, product.unit)
    output = MeasurementSpace(("pair",), (4,), product.quantity, product.unit)
    reference = vector([10, 20, 33, 54, 60])

    class Response:
        space = source
        domain = product.valid

        def predict(self, field, positions):
            return reference[positions], np.zeros(len(positions), dtype=np.uint8)

    response = compose_response(
        [(source, cast(MeasurementResponse, Response()))], output, weights, output_positions=rows
    )
    assert response is not None
    np.testing.assert_array_equal(response.domain, [True, False, True, False])
    np.testing.assert_array_equal(response.predict(cast(Any, None))[0], [23, np.nan, 44, np.nan])
    # A shared bias and common noise cancel; reuse of the minus read adds correlation.
    joint = np.ones((5, 5), dtype=np.float64) + np.diag(vector([1, 2, 3, 4, 5]))
    errors = MeasurementErrors(
        source,
        vector([11, 12, 13, 14, 15]),
        lambda pos: Covariance.from_matrix(joint[np.ix_(pos, pos)]),
    )
    difference = project_errors(errors, output, weights, output_positions=rows)
    assert difference is not None and difference.covariance_provider is not None
    np.testing.assert_array_equal(difference.signed_bias, [2, 0, 3, 0])
    assert difference.covariance_provider([0, 1]) is None
    result = difference.covariance_provider([2, 0])
    assert result is not None
    np.testing.assert_array_equal(result.to_dense(max_bytes=32), [[5, 1], [1, 4]])
    with pytest.raises(ValueError, match="complementary"):
        port_difference_weights(product, spectra, indices([[2, 3]]))
    absent, rows = port_difference_weights(product, replace(spectra, phase=None), pairs)
    assert absent.shape == (0, 5) and rows.size == 0


@pytest.mark.parametrize(
    "invalid",
    [
        dict(coordinate_index=indices([0, 0, 3, 0, -1])),
        dict(profile_offsets=indices([0, 2, 1, 5, 7, 7])),
        dict(profile_offsets=indices([0, 2, 2, 4, 7, 7])),
        dict(centers=vector([465, 470, -1, 472, np.nan])),
        dict(relative_response=vector([np.nan] * 7)),
        dict(coordinates=("nm", "cm")),
        dict(profile_offsets=indices([0, 7])),
        dict(centers=np.ones(5, dtype=np.float32)),
    ],
)
def test_rejects_misaligned_profile_metadata(invalid):
    with pytest.raises(ValueError):
        replace(characterization(), **cast(Any, invalid))


@pytest.mark.parametrize(
    "invalid",
    [
        dict(port=np.array([0, 0], np.uint8)),
        dict(port=np.array([1, 2], np.uint8)),
        dict(arms=(("first", "first"),)),
        dict(port=np.array([1, 0], np.int8)),
        dict(phase_offset_rad=np.zeros(2, np.float32)),
    ],
)
def test_phase_validation_requires_explicit_role_and_arm_order(invalid):
    state = PhaseConventions(
        (("first", "second"),), indices([0, -1]), np.array([1, 0], np.uint8), vector([1, np.nan])
    )
    with pytest.raises(ValueError):
        replace(state, **cast(Any, invalid))
