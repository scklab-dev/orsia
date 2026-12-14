import pytest

from orsia_foundations import GeographicPoint


@pytest.mark.parametrize(
    "latitude, longitude",
    [(-90.1, 0), (90.1, 0), (0, -181), (0, 361), (float("inf"), 0), (0, float("nan"))],
)
def test_invalid_coordinates(latitude: float, longitude: float) -> None:
    with pytest.raises(ValueError):
        GeographicPoint(latitude, longitude)


def test_collocation_preserves_longitude_conventions() -> None:
    west = GeographicPoint(-90, -180)
    east = GeographicPoint(-90, 180)
    assert west != east and west.is_collocated_with(east)
    origin = GeographicPoint(90, 360)
    assert origin.is_collocated_with(GeographicPoint(90, 5e-11))
    assert not origin.is_collocated_with(GeographicPoint(90, 2e-10))
    assert not origin.is_collocated_with(GeographicPoint(89, 0))
