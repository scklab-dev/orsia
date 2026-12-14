"""Check independent gas tabulations before any atmospheric budget is imposed."""

from dataclasses import replace

import numpy as np
import pytest

from orsia_atmosphere import AltitudeReference
from orsia_foundations.species import GasSpecies


def test_reference_alignment_and_independent_mole_fractions() -> None:
    height = np.array([0, 500], dtype=np.float32)
    ratio = np.array([0.6, 0.7], dtype=np.float32)
    oxygen = GasSpecies("O2")
    gases = {oxygen: ratio, GasSpecies("N2"): ratio}
    profile = AltitudeReference(
        height,
        np.array([100000, 95000], dtype=np.float32),
        np.array([290, 285], dtype=np.float32),
        gases,
    )
    ratio[:] = 0
    height[:] = -1
    gases.clear()
    assert profile.mole_fractions[oxygen][0] == pytest.approx(0.6)
    assert len(profile.mole_fractions) == 2 and not profile.mole_fractions[oxygen].flags.writeable
    assert profile.altitude_m[0] == 0 and profile.altitude_m.dtype == np.float32
    with pytest.raises(ValueError, match="aligned"):
        replace(profile, temperature_k=profile.temperature_k[:1])
    with pytest.raises(ValueError, match="increase"):
        replace(profile, altitude_m=height)
    with pytest.raises(ValueError, match="fraction"):
        replace(profile, mole_fractions={oxygen: height})
