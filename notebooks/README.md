# Orsia notebooks

All three notebooks include saved figures. To run them, start in the repository root and follow the [development setup](../DEVELOPMENT.md#environment). Execution uses the current workspace interpreter. The commands below leave saved results unchanged.

- [Two-band filter mosaic](filter_mosaic_response.ipynb) uses synthetic filters and a static camera. No provider files are needed.
- [Five-band comparison](era5_hitran_sasktran2_five_bands.ipynb) compares Orsia and SASKTRAN2 radiances for the same atmospheric column. See [solver controls and execution](../DEVELOPMENT.md#five-band-radiance-comparison).
- [SWIR instrument response](era5_hitran_instrument_responses.ipynb) compares a wide filter and an eight-band mosaic, then simulates a scan over Toulouse. See [sampling and execution](../DEVELOPMENT.md#swir-spectral-response-and-band-radiance).

Run the synthetic notebook with:

```sh
MPLBACKEND=module://matplotlib_inline.backend_inline devbox run -- uv run --locked --all-packages jupyter execute --timeout=1800 notebooks/filter_mosaic_response.ipynb
```

## Atmospheric inputs

The two ERA5/HITRAN notebooks read local files. They use `outputs/` by default. To reuse an existing preparation, set `ORSIA_FIVE_BAND_INPUTS` to the absolute path of the directory containing all four entries below. Keep the directory structure intact because the enriched manifest uses relative paths to the baseline files.

| Directory | Required contents |
| --- | --- |
| `five-band-inputs/` | Normalized ERA5 profile, solar spectrum and baseline line and partition files. |
| `five-band-enriched-inputs/` | `manifest.json`, trace-gas profiles, additional spectroscopy and the files named in the receipt. |
| `spectroscopy/five-band/` | `manifest.json` and its line, ultraviolet measurement and source files. |
| `spectroscopy/mt-ckd-4.3/` | `manifest.json` and the native MT_CKD 4.3 water coefficient file. |

If you have these inputs, go to [Verify and run](#verify-and-run). Neither notebook needs provider credentials or cached radiances.

### Prepare missing inputs

The [previous public revision](https://github.com/scklab-dev/orsia/blob/2e343b8c30d8cb8ecdadfa05f4d7703af0a86e5b/notebooks/README.md#acquire-missing-atmospheric-inputs-explicitly) contains the acquisition and archive writers for this experiment. Keep that revision in a separate worktree so its libraries and environment stay separate from the current ones. From the current repository root, use a full Git clone and an unused sibling path:

```sh
git worktree add --detach ../orsia-inputs-2e343b8 2e343b8c30d8cb8ecdadfa05f4d7703af0a86e5b
cd ../orsia-inputs-2e343b8
devbox run -- just setup
```

For a new acquisition, configure [Climate Data Store access](https://cds.climate.copernicus.eu/how-to-api) for ERA5 pressure levels. In this preparation worktree only, copy `.env.example` to `.env`, restrict its permissions and fill in `CDSAPI_URL` and `CDSAPI_KEY`. Existing environment variables take precedence. Keep credentials and `outputs/` private.

The following commands contact external providers and write local files under `outputs/`. Run them only with the required provider access. If you already have both acquisition directories, place them under `outputs/` in this worktree and skip these two commands.

```sh
devbox run -- just --justfile notebooks/justfile prepare-five-band
devbox run -- just --justfile notebooks/justfile prepare-five-band-enriched --download
```

Supply the native [AER MT_CKD 4.3](https://github.com/AER-RC/MT_CKD_H2O/tree/4.3) file `data/absco-ref_wv-mt-ckd.nc` as `outputs/MT_CKD-4.3.nc`. If you need to download it, run this command once in the preparation worktree. The destination must be new.

```sh
devbox run -- uv run --locked --no-sync --all-packages python -c 'from pathlib import Path; from orsia_data import download_mt_ckd_water; download_mt_ckd_water(edition="4.3", destination=Path("outputs/MT_CKD-4.3.nc"))'
```

Verify the acquired files and import the spectroscopy collection and water coefficients locally. The first command also synchronises the reader dependencies. The second writes the two `spectroscopy/` directories on first use. To verify an existing import, omit `--water-continuum` and its argument.

```sh
devbox run -- just --justfile notebooks/justfile prepare-five-band-enriched
devbox run -- just --justfile notebooks/justfile prepare-spectroscopy --water-continuum outputs/MT_CKD-4.3.nc
export ORSIA_FIVE_BAND_INPUTS="$PWD/outputs"
cd -
```

The last command returns to the current repository root. Keep the prepared files available at the exported path. In a new shell, set the variable again or copy the four directories together into the current workspace's `outputs/`.

### Verify and run

From the current repository root, check the inputs before starting a full calculation:

```sh
devbox run -- just python -c 'import os; from pathlib import Path; from notebooks.support.five_band_inputs import read_inputs; read_inputs(Path(os.environ.get("ORSIA_FIVE_BAND_INPUTS", "outputs")).expanduser().resolve()); print("Inputs verified")'
```

The [input reader](support/five_band_inputs.py) checks SHA-256 digests against local manifests and reads the atmospheric and spectral inputs. If a file is missing or a digest differs, restore the matching files and manifests before retrying. These checks assume trusted manifests. A new download can differ from a saved run when a provider updates a product.

After `Inputs verified`, use the execution commands in [DEVELOPMENT.md](../DEVELOPMENT.md#five-band-radiance-comparison). To preserve the saved results, omit `--inplace`. Reduced runs use `ORSIA_FIVE_BAND_QUICK=1` or `ORSIA_INSTRUMENT_QUICK=1`. Their sample counts differ from the saved runs.

## Provenance and attribution

The notebook code and Orsia-authored figures are covered by the [repository license](../LICENSE). The underlying provider files are acquired separately and retain their own terms. Cite the inputs used for your run.

- **ERA5:** Contains modified Copernicus Climate Change Service information. The saved experiments use temperature and specific humidity from the [ERA5 hourly pressure-level data](https://doi.org/10.24381/cds.bd0915c6), Copernicus Climate Data Store, at 0° latitude, 0° longitude on 2024-01-15 at 12:00 UTC. The notebook authors are responsible for their use of these data. See the [dataset and license](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels).
- **HITRAN:** The line files were acquired through HAPI with bundled partition functions. The acquisition records label the database `current` rather than identifying a fixed edition. Follow the [HITRAN citation policy](https://hitran.org/citepolicy/) for the edition used. For HITRAN2024, see [Gordon et al. (2026)](https://doi.org/10.1016/j.jqsrt.2026.109807). The saved label alone does not establish that edition.
- **Additional references:** The inputs include AER MT_CKD 4.3 water coefficients, LASP LISIRD TSIS-1 HSRS solar irradiance (`tsis1_hsrs_p025nm`), the MIPAS 2001 equatorial daytime profile, [ozone data from Serdyuchenko, Gorshelev, Weber and Burrows](https://zenodo.org/records/5793207) and University of Bremen SCIAMACHY cross sections for SO₂ and NO₂. The [enrichment script](https://github.com/scklab-dev/orsia/blob/2e343b8c30d8cb8ecdadfa05f4d7703af0a86e5b/notebooks/support/prepare_five_band_enriched.py) records the profile and cross-section selections.
- **Toulouse geometry:** The epoch, location, altitude and speed value come from the [earlier Space-Track scenario](https://github.com/scklab-dev/orsia/blob/2e343b8c30d8cb8ecdadfa05f4d7703af0a86e5b/notebooks/data/gesat-toulouse-2025.json), derived from USSPACECOM GP_HISTORY elements via Space-Track and Skyfield. The notebook uses the earlier ground-speed value as a prescribed eastward platform speed and calculates the nadir motion separately. The scan is a simulation with a fixed optical orientation in the terrestrial frame.
