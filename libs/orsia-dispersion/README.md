# Orsia Dispersion

Estimate how much of a passive release falls inside each image cell and atmospheric layer. Use a Gaussian puff for a snapshot of a finite release, a sequence of puffs for time-varying transport or a stationary plume for a steady source.

## How much of a puff lies inside the image?

A 2 kg puff is centred 50 m above a reflecting plane. Two adjacent cells share the puff centre on their common edge. Each cell covers 100 m by 200 m. Split the column at 50 m to find the mass in each half of the sampled height range.

![The puff centre lies at x = 0 m and z = 50 m. The two cells and two layers define four regions. The Gaussian tails continue beyond the grid.](puff-grid.svg)

```python
import numpy as np
from orsia_dispersion.evaluation import pixel_layer_moments
from orsia_dispersion.puffs.population import GaussianPuffs

puff = GaussianPuffs(
    time_s=30.0,
    masses_kg=np.array([2.0], dtype=np.float64),
    centres_m=np.array([[0, 0, 50]], dtype=np.float64),
    covariances_m2=np.diag(np.array([50**2, 50**2, 25**2], dtype=np.float64))[None],
    boundary="reflecting",
)
x = np.array([-100, 0, 100], dtype=np.float64)
y = np.array([-100, 100], dtype=np.float64)
mass_per_area, first = pixel_layer_moments(
    puff, x_edges_m=x, y_edges_m=y,
    layer_interfaces_m=np.array([0, 50, 100], dtype=np.float64),
)
area = np.diff(y)[:, None] * np.diff(x)[None, :]
mass_kg = mass_per_area * area[:, :, None]
print(mass_kg.shape)  # (1, 2, 2): y, x, layer
print(mass_kg.sum().round(3))
```

The cells capture about 1.78 kg. Reflection keeps mass above `z = 0`, but some mass lies beyond the horizontal edges or above 100 m. Enlarge the domain to capture more of the tails. Refining cells within the same domain changes the distribution among cells.

`mass_per_area` is in kg/m². The first vertical moment per area, `first`, is in kg/m. Where `mass_per_area` is positive, `first / mass_per_area` gives the mean height of the captured mass in metres. To compare with [atmospheric amounts](../orsia-atmosphere/README.md), convert mass to molecules for the released species and match the layer boundaries and horizontal area.

## Choose the release and the ground boundary

- **Snapshot.** Give `GaussianPuffs` one mass, an `(x, y, z)` centre and a 3 by 3 covariance per puff. Use `boundary="free"` for unbounded space or `boundary="reflecting"` for reflection at `z = 0`. With reflection, every centre must have `z ≥ 0` and both the `xz` and `yz` covariances must be exactly zero. Otherwise the constructor raises `ValueError`.
- **Release history.** Pass `PuffReleases` from `orsia_dispersion.puffs.population`, increasing output times, wind and diffusivity functions and `PuffTransportSettings` to `simulate_puffs` in `orsia_dispersion.puffs.simulation`. Use one time origin in seconds. Each output pairs a snapshot with mass, integration and forcing diagnostics. Apply `pixel_layer_moments` to each snapshot separately.
- **Steady source.** Pass a `StationaryGaussianPlume` from `orsia_dispersion.stationary` to the same integration function. Align x downwind and y across the wind. This model assumes class D stability.

Use increasing edges and interfaces in one local Cartesian frame in metres, with `float64` arrays. Supply `relief_z_m` in `(y, x)` order to exclude material below terrain. Relief clips the integral without moving the reflecting plane or changing the horizontal area. Unknown relief gives `NaN` where it can affect the result.

For time-varying releases, check the result after reducing the time step and adding output times. Each requested time can change the step sequence. The probe radius controls where the model checks the forcing. A small residual at the probes can miss shear between them. Consume each simulation iterator from one thread at a time.

[Run the examples from source](../../DEVELOPMENT.md#environment) · [Orsia libraries](../../README.md#libraries)
