"""Dated orbital state, interpolation and in-process propagation contracts."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import permutations
from math import radians, tau
from pathlib import Path
from subprocess import Popen
from typing import Any, cast

import numpy as np
import pytest
import satkit

from orsia_foundations.time import TimeInterval
from orsia_geometry import frames
from orsia_geometry.frames import (
    CartesianStates,
    Frame,
    frame_rotations,
    transform_rays,
    transform_states,
)
from orsia_geometry.orbit.elements import (
    OsculatingElements,
    SGP4MeanElements,
)
from orsia_geometry.orbit.ephemeris import Ephemeris
from orsia_geometry.orbit.propagation.numerical import NumericalPropagator
from orsia_geometry.orbit.propagation.sgp4 import SGP4Propagator
from orsia_geometry.orbital_data import configure_orbital_data, eop_coverage, update_orbital_data

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
VALIDITY = TimeInterval(EPOCH, 0, 3)
X = np.array([1.0, 0, 0], dtype=np.float64)


def times(values):
    return np.array(values, dtype=np.float64)


def state(t, frame: Frame = "GCRS"):
    t = times(t)
    return CartesianStates(EPOCH, frame, t, (2 + t[:, None]) * X, np.tile(X, (len(t), 1)))


@pytest.fixture(autouse=True)
def offline_satkit(monkeypatch):
    monkeypatch.setenv("SATKIT_OFFLINE", "1")


def rotation(t, *, validity, from_frame, to_frame):
    a = (0 if from_frame == to_frame else 0.01) * t
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return np.stack((c, -s, z, s, c, z, z, z, o), axis=-1).reshape(-1, 3, 3)


def test_cartesian_snapshot_and_invalid_inputs():
    old = state([1, 3, 1])
    t = old.times_s.copy()
    v = old.velocities_m_s.copy()
    sample = CartesianStates(EPOCH, "GCRS", t, old.positions_m, v)
    t[:] = 0
    v[:] = np.nan
    np.testing.assert_array_equal(sample.times_s, [1, 3, 1])
    np.testing.assert_array_equal(sample.velocities_m_s, old.velocities_m_s)
    for value in (sample.times_s, sample.positions_m, sample.velocities_m_s):
        assert not value.flags.writeable
    for changes in (
        dict(frame="J2000"),
        dict(positions_m=times([1, 0, 0])),
        dict(velocities_m_s=v),
        dict(times_s=t.astype(np.float32)),
    ):
        with pytest.raises(ValueError):
            replace(sample, **cast(dict[str, Any], changes))


def test_transform_state_identity_empty_and_invalid_support():
    samples = state([2, 0, 1, 2])
    result = transform_states(samples, validity=VALIDITY, to_frame="GCRS")
    assert result.frame == "GCRS"
    np.testing.assert_array_equal(result.positions_m, samples.positions_m)
    empty = transform_states(state([]), validity=VALIDITY, to_frame="ITRF")
    assert empty.positions_m.shape == (0, 3) and empty.frame == "ITRF"
    assert frame_rotations(times([]), validity=VALIDITY).shape == (0, 3, 3)
    identity = frame_rotations(samples.times_s, validity=VALIDITY, to_frame="GCRS")
    np.testing.assert_array_equal(identity, np.broadcast_to(np.eye(3, dtype=np.float64), (4, 3, 3)))
    with pytest.raises(ValueError, match="epoch"):
        transform_states(
            samples, validity=replace(VALIDITY, epoch=EPOCH + timedelta(1)), to_frame="ITRF"
        )
    with pytest.raises(ValueError, match="validity"):
        transform_states(state([4]), validity=VALIDITY, to_frame="ITRF")


@pytest.mark.parametrize("leading", [(), (2, 0, 4), (2, 3, 4)])
def test_ray_shapes_and_identity(monkeypatch, leading):
    monkeypatch.setattr(frames, "frame_rotations", rotation)
    dates = np.full(leading, 0.5, dtype=np.float64)
    vectors = np.broadcast_to(X, (*leading, 3))
    for target, angle in (("ITRF", 0.005), ("GCRS", 0)):
        pos, ray = transform_rays(dates, vectors, vectors, validity=VALIDITY, to_frame=target)
        assert pos.shape == (*leading, 3) and pos.flags.writeable
        np.testing.assert_allclose(
            pos, np.broadcast_to([np.cos(angle), np.sin(angle), 0], pos.shape)
        )
        np.testing.assert_array_equal(pos, ray)
    with pytest.raises(ValueError, match="rays"):
        transform_rays(
            dates, vectors, 2 * vectors + (1 if dates.size == 0 else 0), validity=VALIDITY
        ) if dates.size else transform_rays(dates, X, 2 * X, validity=VALIDITY)


@pytest.mark.parametrize(("source", "target"), tuple(permutations(["GCRS", "TEME", "ITRF"], 2)))
def test_satkit_frame_pairs_and_velocity(source: Frame, target: Frame, monkeypatch):
    def forbid_worker(*args, **kwargs):
        pytest.fail("a frame transform must not start a worker")

    monkeypatch.setattr(Popen, "__init__", forbid_worker)
    dates = times([2.5, 0, 1, 2.5])
    positions = np.broadcast_to(7e6 * X, (dates.size, 3))
    velocities = np.broadcast_to(times([0, 7500, 0]), positions.shape)
    samples = CartesianStates(EPOCH, source, dates, positions, velocities)
    result = transform_states(samples, validity=VALIDITY, to_frame=target)
    rotations = frame_rotations(dates, validity=VALIDITY, from_frame=source, to_frame=target)
    expected_first = satkit.frametransform.rotation(
        getattr(satkit.frame, "GCRF" if source == "GCRS" else source),
        getattr(satkit.frame, "GCRF" if target == "GCRS" else target),
        satkit.time.from_datetime(EPOCH) + satkit.duration(seconds=2.5),
    ).to_rotation_matrix()
    np.testing.assert_allclose(rotations[0], expected_first, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(rotations[0], rotations[-1])
    np.testing.assert_array_equal(result.times_s, dates)
    np.testing.assert_allclose(
        result.positions_m, np.einsum("nij,nj->ni", rotations, positions), atol=1e-8, rtol=0
    )
    spin = result.velocities_m_s - np.einsum("nij,nj->ni", rotations, velocities)
    if "ITRF" in (source, target):
        np.testing.assert_allclose(np.linalg.norm(spin, axis=-1), 510.45, atol=0.01, rtol=0)
    else:
        np.testing.assert_allclose(spin, 0, atol=1e-10, rtol=0)
    reverse = transform_states(result, validity=VALIDITY, to_frame=source)
    np.testing.assert_allclose(reverse.positions_m, positions, atol=1e-8, rtol=0)
    np.testing.assert_allclose(reverse.velocities_m_s, velocities, atol=1e-8, rtol=0)


def test_rotations_use_elapsed_si_time_across_utc_leap_second():
    epoch = datetime(2017, 1, 1, tzinfo=UTC)
    before = epoch - timedelta(seconds=1)
    through_leap = frame_rotations(times([2, 3]), validity=TimeInterval(before, 0, 3))
    from_midnight = frame_rotations(times([0, 1]), validity=TimeInterval(epoch, 0, 1))
    np.testing.assert_array_equal(through_leap, from_midnight)


def test_eop_coverage_distinguishes_observations_across_a_leap_second(monkeypatch):
    epoch = datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC)
    first = satkit.time.from_datetime(epoch)
    observed = satkit.time.from_datetime(datetime(2017, 1, 1, tzinfo=UTC))
    last = observed + satkit.duration(seconds=1)
    monkeypatch.setattr(satkit.frametransform, "eop_coverage", lambda: (first, observed, last))
    assert eop_coverage(epoch, allow_predictions=False) == TimeInterval(epoch, 0, 2)
    assert eop_coverage(epoch, allow_predictions=True) == TimeInterval(epoch, 0, 3)
    with pytest.raises(ValueError, match="boolean"):
        eop_coverage(epoch, allow_predictions=cast(bool, "False"))
    with pytest.raises(ValueError, match="UTC"):
        eop_coverage(epoch.replace(tzinfo=None), allow_predictions=True)


def test_orbital_data_offline_blocks_update(monkeypatch, tmp_path):
    downloads = []
    monkeypatch.setattr(satkit.utils, "update_datafiles", lambda: downloads.append(True))
    previous = satkit.utils.is_offline()
    try:
        configure_orbital_data(offline=True)
        with pytest.raises(RuntimeError, match="orbital data directory"):
            configure_orbital_data(offline=False, directory=tmp_path / "absent")
        with pytest.raises(RuntimeError, match="offline"):
            update_orbital_data()
        assert not downloads
        configure_orbital_data(offline=False)
        update_orbital_data()
        assert downloads == [True]
    finally:
        configure_orbital_data(offline=previous)


@pytest.fixture
def native_eop_coverage():
    # SatKit 0.24.1 loads DE440 even with the third-body forces disabled.
    if not any(
        (Path(directory) / "linux_p1550p2650.440").is_file()
        for directory in satkit.utils.data_search_dirs()
    ):
        pytest.skip("SatKit DE440 file not provisioned")
    coverage = satkit.frametransform.eop_coverage()
    if coverage is None:
        pytest.skip("SatKit EOP table not provisioned")
    return coverage


def test_numerical_arc_against_kepler(native_eop_coverage):
    mu, a, e = 3.986004415e14, 7.3e6, 0.04
    n = np.sqrt(mu / a**3)
    # Rounding an independent duration can shift the native stop by one tick.
    start, stop = 10.0000006, 12010.0000014
    validity = TimeInterval(EPOCH, start, stop)
    initial = CartesianStates(
        EPOCH,
        "GCRS",
        times([start]),
        times([[a * (1 - e), 0, 0]]),
        times([[0, n * a * np.sqrt((1 + e) / (1 - e)), 0]]),
    )
    orbit = NumericalPropagator(
        initial,
        validity,
        gravity_degree=0,
        use_sun_gravity=False,
        use_moon_gravity=False,
    )
    query = times([stop, start, 500.5, 8000, 500.5])
    anomalies = mean_anomalies = n * (query - start)
    for _ in range(8):
        anomalies = mean_anomalies + e * np.sin(anomalies)
    c, s = np.cos(anomalies), np.sin(anomalies)
    b = a * np.sqrt(1 - e**2)
    z = np.zeros_like(query)
    exact_position = np.column_stack((a * (c - e), b * s, z))
    exact_velocity = np.column_stack((-a * s, b * c, z)) * (n / (1 - e * c))[:, None]
    states = orbit(query)
    assert states.epoch == EPOCH and states.frame == "GCRS"
    np.testing.assert_array_equal(states.times_s, query)
    np.testing.assert_allclose(states.positions_m, exact_position, atol=0.01, rtol=0)
    np.testing.assert_allclose(states.velocities_m_s, exact_velocity, atol=1e-5, rtol=0)
    terrestrial = transform_states(states, validity=validity, to_frame="ITRF")
    np.testing.assert_array_equal(terrestrial.times_s, query)
    np.testing.assert_array_equal(terrestrial.positions_m[2], terrestrial.positions_m[4])


@pytest.mark.parametrize("at_start", [True, False])
def test_numerical_arc_at_native_coverage_boundary(native_eop_coverage, at_start):
    first, _, last = native_eop_coverage
    start, stop = (240, 241) if at_start else (-7600, -7560)
    epoch = (first if at_start else last).to_datetime()
    validity = TimeInterval(epoch, start, stop)
    elements = OsculatingElements(7e6, 0.001, 0.6, 0.1, 0.2, 0.3)
    orbit = NumericalPropagator(elements.to_state(epoch, start), validity)
    states = orbit(times([stop, start]))
    assert np.linalg.norm(states.positions_m[0] - states.positions_m[1]) > 7e3


def test_numerical_eop_requirement_blocks_integration_before_native_call(monkeypatch):
    interval = TimeInterval(EPOCH, 0, 60)
    required = NumericalPropagator.required_eop_interval(interval)
    assert required == TimeInterval(EPOCH, -240, 7620)
    origin = satkit.time.from_datetime(EPOCH)
    first = origin + satkit.duration(seconds=required.start_s)
    native_last = origin + satkit.duration(seconds=interval.stop_s + 240)

    def forbidden(*args, **kwargs):
        pytest.fail("must not integrate without coverage of the entire required interval")

    monkeypatch.setattr(satkit, "propagate", forbidden)
    for coverage, message in (
        (None, "no Earth orientation"),
        ((first, origin, native_last), "EOP coverage"),
    ):
        monkeypatch.setattr(
            satkit.frametransform, "eop_coverage", lambda coverage=coverage: coverage
        )
        with pytest.raises(RuntimeError, match=message):
            NumericalPropagator(state([0]), interval)

    # Even sub-microsecond out-of-coverage dates must not pass by rounding inwards.
    last = origin + satkit.duration(seconds=required.stop_s)
    monkeypatch.setattr(satkit.frametransform, "eop_coverage", lambda: (first, origin, last))
    for start, stop in ((-1e-7, 60), (0, 60 + 1e-7)):
        with pytest.raises(RuntimeError, match="EOP coverage"):
            NumericalPropagator(state([start]), TimeInterval(EPOCH, start, stop))


def test_numerical_validates_before_reading_eop(monkeypatch):
    def forbidden():
        pytest.fail("invalid inputs must not read EOP coverage")

    monkeypatch.setattr(satkit.frametransform, "eop_coverage", forbidden)
    for invalid in (TimeInterval(EPOCH, 0, 0), TimeInterval(EPOCH, -1.7e308, 1.7e308)):
        with pytest.raises(ValueError, match="positive"):
            NumericalPropagator.required_eop_interval(invalid)
    for initial in (state([]), state([0, 0]), state([1]), state([0], "ITRF")):
        with pytest.raises(ValueError, match="one GCRS state"):
            NumericalPropagator(initial, VALIDITY)
    with pytest.raises(ValueError, match="centre"):
        NumericalPropagator(replace(state([0]), positions_m=times([[0, 0, 0]])), VALIDITY)
    for settings in ({"gravity_degree": 71}, {"gravity_order": 5}, {"gravity_order": 0.5}):
        with pytest.raises(ValueError, match="EGM96"):
            NumericalPropagator(state([0]), VALIDITY, **cast(dict[str, Any], settings))
    with pytest.raises(ValueError, match="boolean"):
        NumericalPropagator(state([0]), VALIDITY, use_moon_gravity=cast(bool, "yes"))
    with pytest.raises(ValueError, match="tolerances"):
        NumericalPropagator(state([0]), VALIDITY, rel_error=np.nan)


def test_numerical_keeps_one_arc_and_evaluates_without_eop(monkeypatch):
    origin = satkit.time.from_datetime(EPOCH)
    last = origin + satkit.duration(seconds=7563)
    first = origin - satkit.duration(seconds=240)
    monkeypatch.setattr(satkit.frametransform, "eop_coverage", lambda: (first, origin, last))
    calls = []

    class Arc:
        def interp(self, instants):
            assert [(t - origin).seconds for t in instants] == [0, 1, 3]
            return np.repeat(times([[0], [1], [3]]), 6, axis=1)

    def integrate(**kwargs):
        calls.append(kwargs)
        return Arc()

    monkeypatch.setattr(satkit, "propagate", integrate)
    orbit = NumericalPropagator(state([0]), VALIDITY, gravity_order=2)
    assert len(calls) == 1
    call = calls[0]
    assert call["begin"] == origin and (call["end"] - origin).seconds == 3
    settings = call["propsettings"]
    assert settings.require_eop_coverage and settings.enable_interp
    assert (settings.gravity_degree, settings.gravity_order) == (4, 2)

    def forbidden():
        pytest.fail("arc evaluation must not consult EOPs")

    monkeypatch.setattr(satkit.frametransform, "eop_coverage", forbidden)
    query = times([3, 0, 1, 1])
    result = orbit(query)
    empty = orbit(times([]))
    assert empty.positions_m.shape == empty.velocities_m_s.shape == (0, 3)
    for invalid in (times([-1]), times([4]), times([np.nan]), query.astype(np.float32)):
        with pytest.raises(ValueError):
            orbit(cast(Any, invalid))
    del orbit
    query[:] = -1
    assert result.frame == "GCRS" and result.epoch == EPOCH
    np.testing.assert_array_equal(result.times_s, [3, 0, 1, 1])
    np.testing.assert_array_equal(result.positions_m[:, 0], [3, 0, 1, 1])
    assert not result.positions_m.flags.writeable
    assert len(calls) == 1


def test_numerical_reports_engine_errors(monkeypatch):
    origin = satkit.time.from_datetime(EPOCH)
    first = origin - satkit.duration(seconds=500)
    last = origin + satkit.duration(seconds=9000)

    def failed(*args, **kwargs):
        raise ValueError("native data failure")

    monkeypatch.setattr(satkit.frametransform, "eop_coverage", failed)
    with pytest.raises(RuntimeError, match="cannot read.*coverage"):
        NumericalPropagator(state([0]), VALIDITY)
    monkeypatch.setattr(satkit.frametransform, "eop_coverage", lambda: (first, origin, last))
    with pytest.raises(ValueError, match="microsecond resolution"):
        NumericalPropagator(state([0]), TimeInterval(EPOCH, 0, 1e-7))
    monkeypatch.setattr(satkit, "propagate", failed)
    with pytest.raises(RuntimeError, match="integration failed"):
        NumericalPropagator(state([0]), VALIDITY)

    class Arc:
        interp = staticmethod(failed)

    monkeypatch.setattr(satkit, "propagate", lambda **kwargs: Arc())
    orbit = NumericalPropagator(state([0]), VALIDITY)
    with pytest.raises(RuntimeError, match="interpolation failed"):
        orbit(times([1]))


def test_ephemeris_support_and_nodes():
    for bad in (state([0]), state([2, 1]), state([1, 1]), state([0, 1], "TEME")):
        with pytest.raises(ValueError, match="increasing GCRS"):
            Ephemeris(bad)
    nodes = state([0, 1, 3])
    orbit = Ephemeris(nodes)
    np.testing.assert_array_equal(orbit(nodes.times_s).positions_m, nodes.positions_m)
    np.testing.assert_allclose(
        orbit(times([2, 0.5, 1])).positions_m, state([2, 0.5, 1]).positions_m
    )
    assert orbit(times([])).positions_m.shape == (0, 3)
    with pytest.raises(ValueError, match="validity"):
        orbit(times([4]))


def test_sgp4_vallado_satellite_00005_and_order():
    # Vallado satellite 00005, expressed as physical mean elements in TEME.
    elements = SGP4MeanElements(
        norad_id=5,
        epoch=datetime(2000, 1, 1, tzinfo=UTC) + timedelta(days=178.78495062),
        eccentricity=0.1859667,
        inclination_rad=radians(34.2682),
        raan_rad=radians(348.7242),
        argument_of_perigee_rad=radians(331.7664),
        mean_anomaly_rad=radians(19.3264),
        mean_motion_rad_s=10.82419157 * (tau / 86400),
        bstar_per_earth_radius=0.28098e-4,
        mean_motion_dot_rad_s2=0.00000023 * (2 * tau / 86400**2),
    )
    start = elements.epoch - timedelta(seconds=2)
    orbit = SGP4Propagator(elements, TimeInterval(start, 0, 21602))
    result = orbit(times([21602, 2, 21602]))
    assert result.frame == "TEME" and result.epoch == start
    np.testing.assert_array_equal(result.times_s, [21602, 2, 21602])
    np.testing.assert_allclose(
        result.positions_m[1] / 1000,
        [7022.46529266, -1400.08296755, 0.03995155],
        atol=0.00005,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.velocities_m_s[1] / 1000, [1.893841015, 6.405893759, 4.534807250], atol=1e-7, rtol=0
    )
    np.testing.assert_array_equal(result.positions_m[0], result.positions_m[2])
    assert orbit(times([])).positions_m.shape == (0, 3)
    # Select the same instant from two origins on either side of the leap.
    elements = replace(elements, epoch=datetime(2017, 1, 1, tzinfo=UTC))
    before = elements.epoch - timedelta(seconds=1)
    through_leap = SGP4Propagator(elements, TimeInterval(before, 0, 2))
    at_midnight = SGP4Propagator(elements, TimeInterval(elements.epoch, 0, 1))
    np.testing.assert_array_equal(
        through_leap(times([2])).positions_m, at_midnight(times([0])).positions_m
    )


def test_osculating_state():
    elements = OsculatingElements(7e6, 0.0, 0.0, 0.0, 0.0, 0.0)
    initial = elements.to_state(EPOCH, 1)
    assert initial.frame == "GCRS" and initial.times_s.item() == 1
    np.testing.assert_allclose(initial.positions_m, [[7e6, 0, 0]], atol=1e-8)
    with pytest.raises(ValueError, match="osculating"):
        replace(elements, eccentricity=1).to_state(EPOCH)
