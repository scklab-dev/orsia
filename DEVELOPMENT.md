# Developing Orsia Next

Run the commands in this guide from the Orsia Next workspace root. See the [root README](README.md) for the implemented library inventory.

## Environment

[Devbox](devbox.json) provides the command-line tools. [.python-version](.python-version) pins free-threaded CPython 3.14.3. [pyproject.toml](pyproject.toml) declares the workspace members and development tools, and [uv.lock](uv.lock) records their resolution. Each library declares its runtime requirements in its own `pyproject.toml`. Keep the declared launchers and locked resolution; use the workspace environment rather than host tools or a sibling environment. Update locks through the owning tool.

`devbox run -- just setup` provisions the pinned interpreter and synchronises the workspace's `.venv`. Setup can download tools and packages. For a provisioned environment, set `UV_NO_SYNC=1` to prevent `uv run` from synchronising it during checks. Set `UV_OFFLINE=1` to disable UV network access. Devbox limits common numerical libraries to one thread by default. Leave CPU capacity for other work when choosing build jobs, test workers and numerical-library threads. Keep benchmarks single-threaded when their protocol requires it.

## Commands

Run recipes from the [root justfile](justfile) with `devbox run -- just <recipe>`.

| Recipe | Purpose |
| --- | --- |
| `setup` | Install the pinned interpreter and synchronise the locked workspace. |
| `fmt [paths...]` | Format Python files and apply lint fixes. |
| `fmt-check [paths...]`, `lint [paths...]` | Check formatting or lint without changing source files. |
| `typecheck [args...]` | Run Pyrefly on the configured workspace or pass explicit arguments. |
| `complexity` | Compare per-function complexity with the reviewed baseline. |
| `test [workers]` | Run the test suite with four worker processes by default and enforce aggregate and per-library coverage. |
| `check` | Run formatting, lint, complexity, typing and the test suite. |
| `build` | Build wheels and source distributions for all workspace libraries. |
| `python <args...>` | Run Python in the locked workspace. |
| `lock` | Update the UV lockfile after changing declared dependencies. |

`check` uses the same four-worker default. For a sequential run with the same coverage gates, use `devbox run -- just test 0`. Use the [test justfile](tests/justfile) for a focused pytest run without coverage:

```bash
devbox run -- just --justfile tests/justfile pytest libs/orsia-foundations/tests
```

Use existing recipes for established workflows. For one-off work, use `devbox run -- <command>` with the project launcher when needed. Add a recipe only for a recurring operation or an explicitly requested maintained interface. Prefer parameters for variants of one workflow. Keep the inputs, settings, versions and commands needed to reproduce a retained result with its experiment or documentation.

## Native package checks on macOS

The ForwardDiff distribution check targets macOS arm64 with the pinned free-threaded interpreter. Foundations always includes the C++ extension. Build the Foundations wheel first. When building Radiative outside workspace resolution, place the Foundations wheel in the build resolver's local `--find-links` directory and use `uv build --no-sources`. The Radiative compiler must include `orsia_foundations/forwarddiff.h` from the installed Foundations wheel.

Install the wheels in a new virtual environment outside the workspace with binary-only installation of Foundations. Leave `PYTHON_GIL` unset. Check that the environment contains no `orsia-numerics`, then import `orsia_foundations` and verify that it has not loaded `orsia_foundations.forwarddiff`. Import ForwardDiff and the Radiative extension and check that the GIL remains disabled. Compare values and block Jacobians with the analytic references in the ForwardDiff tests for both precisions. Run numerical calls sequentially and with multiple workers; the import check alone does not test concurrent calls. A wheel tag describes claimed compatibility, not execution evidence on every macOS version covered by the tag.

## Five-band radiance comparison

The [ERA5/HITRAN notebook](notebooks/era5_hitran_sasktran2_five_bands.ipynb) compares top-of-atmosphere radiances from Next and SASKTRAN2. SASKTRAN2 and the notebook tools belong only to the root `dev` group. The notebook runs SASKTRAN2 in a separate process of the same workspace interpreter. On free-threaded macOS the source build uses the Rust nightly installed by `just setup`. The reference extension can enable the GIL in its own process; leave `PYTHON_GIL` unset.

Both ERA5/HITRAN notebooks read local data only. Follow the [input preparation and verification instructions](notebooks/README.md#atmospheric-inputs) before execution. `ORSIA_FIVE_BAND_INPUTS` selects the prepared directory and defaults to `outputs/` in this workspace. Once the files are ready, execution needs no provider credentials, earlier Python environment or cached radiances. See [provenance and attribution](notebooks/README.md#provenance-and-attribution) before reusing the figures.

From the Next workspace root, run the locked development kernel:

```bash
devbox run -- just setup
MPLBACKEND=module://matplotlib_inline.backend_inline devbox run -- uv run --locked --all-packages jupyter execute --inplace --timeout=1800 notebooks/era5_hitran_sasktran2_five_bands.ipynb
```

This updates the notebook figures and timing table in place. Its [scenario](notebooks/data/five-band.json) uses 201 points per band, 32 reference streams and 32 interior nodes per physical layer. For a smoke test, prefix the second command with `ORSIA_FIVE_BAND_QUICK=1` and omit `--inplace` to preserve the full-resolution results. The reduced reference uses 9 points, 8 streams, 4 interior nodes and one warm timing per band. Neither mode establishes physical accuracy or equal-accuracy performance.

## SWIR spectral response and band radiance

The [instrument notebook](notebooks/era5_hitran_instrument_responses.ipynb) uses the same prepared input directory as the five-band comparison. It recomputes the 1645–1655 nm radiance spectrum and predicts how a wide filter and an eight-band mosaic convert it to mean photoelectrons and then to equivalent band radiances. Both cameras receive the same input. A second input adds a synthetic absorption at 1649 nm so the notebook can measure its remaining contrast in each band. The appendix simulates noisy reads and compares native ground footprints in a separate Toulouse scan. Both experiments evaluate the optical pose directly in ITRF and run without an orbit provider or cached legacy radiances.

After `setup`, run from the workspace root:

```bash
MPLBACKEND=module://matplotlib_inline.backend_inline devbox run -- uv run --locked --all-packages jupyter execute --timeout=1800 notebooks/era5_hitran_instrument_responses.ipynb
```

Add `--inplace` to retain the plots and tables from the full run. For an execution check, set `ORSIA_INSTRUMENT_QUICK=1` and omit `--inplace` to preserve the full results. Quick mode uses 21 atmospheric spectral points and only one mosaic read per band, so its coverage differs from the [full Toulouse scan](libs/orsia-observations/README.md#check-coverage-of-a-ground-line).

The main experiment checks flat-reference calibration and compares the integral of each plotted spectrum–response product with the native charge prediction. The appendix checks read counts, calibration, geolocation, footprint union areas and coverage fractions. It maps the area of each ground line observed in all eight bands after seven, eight and nine frames. The full run checks the fractions after frames 8 and 9 against a local tangent-plane calculation. These checks do not qualify the models against flight data.

## Test and coverage policy

The test suite requires at least 90% combined statement and branch coverage across library sources and separately for each implemented library. The denominator includes all modules in the configured library `src/` directories. It excludes tests and development scripts.

Leave `PYTHON_GIL` unset during checks. The import test loads each library in a separate fresh process and verifies that the import leaves the GIL disabled. This verifies import behaviour. Numerical tests compare calculations with reference values and invariants; thread safety needs its own evidence. When checking package installation, test the installed packages independently of workspace resolution.

## Function complexity

[The complexity checker](scripts/check_complexity.py) uses the locked Lizard version to scan the roots in [pyproject.toml](pyproject.toml). It checks cyclomatic complexity (limit 20), non-comment lines (limit 150) and parameters (limit 8) for each function. The [baseline](tests/complexity-baseline.json) records parameter-count allowances for three Data entry points. These allowances preserve distinct provider selection fields, transfer controls, and injectable Space-Track transport and clocks. The line cross-section evaluator has an allowance for the explicit `line_convention` keyword, which preserves the existing call signature and keeps the continuum convention separate from the line profile and atmospheric state. The baseline grants no control-flow or size allowance. Use `devbox run -- just python scripts/check_complexity.py --report` to inspect the current inventory. When adding or modifying functions, review any new violations and run `devbox run -- just complexity`. This check leaves the baseline unchanged.

The `OpticalInstrument.transmittance` allowance covers eight explicit arguments plus `self` in the protocol and its implementations. The signature names the entrance optics, FPA and pixel separately from the sample coordinates and evaluation controls.

The `readout.simulate_reads` allowance keeps the eight inputs of the standalone simulator and separates the reusable thermal model from the acquisition temperatures. Both are keyword-only. The configured `Acquisition.simulate_reads` method reuses the optical setup and stays within the standard limit.

The `NumericalPropagator` constructor allowance covers eight explicit arguments plus `self`. The keyword arguments keep the EGM96 truncation, independent third-body forces and error tolerances explicit without exposing SatKit settings.

The `orsia_inverse.fit.fit_state` parameter-count allowance preserves the separate public controls for state-step, cost and gradient stopping; the evaluation budget; covariance conditioning; the optional prior; and the two rank thresholds. These controls have different numerical effects and no other complexity limit is relaxed.
