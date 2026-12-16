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

The two ERA5/HITRAN notebooks require a prepared set of local files. The repository includes the reader, but neither the data nor the scripts that produce the complete set. If you do not have the files, you can still inspect the saved figures or run the synthetic notebook.

Place the four directories below under `outputs/` at the repository root. To use another location, export `ORSIA_FIVE_BAND_INPUTS` with the absolute path of their common root before starting Jupyter. Preserve the directory structure because the enriched manifest uses relative paths to the baseline files.

| Directory | Required contents |
| --- | --- |
| `five-band-inputs/` | Normalized ERA5 profile, solar spectrum and baseline line and partition files. |
| `five-band-enriched-inputs/` | `manifest.json`, trace-gas profiles, additional spectroscopy and the files named in the receipt. |
| `spectroscopy/five-band/` | `manifest.json` and its line, ultraviolet measurement and source files. |
| `spectroscopy/mt-ckd-4.3/` | `manifest.json` and the native MT_CKD 4.3 water coefficient file. |

### Verify and run

From the repository root, check the inputs before starting either notebook. Neither notebook needs provider credentials or cached radiances.

```sh
devbox run -- just python -c 'import os; from pathlib import Path; from notebooks.support.five_band_inputs import read_inputs; read_inputs(Path(os.environ.get("ORSIA_FIVE_BAND_INPUTS", "outputs")).expanduser().resolve()); print("Inputs verified")'
```

The [input reader](support/five_band_inputs.py) checks SHA-256 digests against local manifests and reads the atmospheric and spectral inputs. If a file is missing or a digest differs, restore the matching files and manifests before retrying. These checks assume trusted manifests. A new download can differ from a saved run when a provider updates a product.

After `Inputs verified`, run the [five-band comparison](../DEVELOPMENT.md#five-band-radiance-comparison) or the [instrument notebook](../DEVELOPMENT.md#swir-spectral-response-and-band-radiance). To preserve the saved results, omit `--inplace`. For reduced sampling, set `ORSIA_FIVE_BAND_QUICK=1` or `ORSIA_INSTRUMENT_QUICK=1`, respectively. The notebooks read these variables from the environment. Orsia does not load `.env`. See [`.env.example`](../.env.example) for the settings.

## Provenance and attribution

The notebook code and Orsia-authored figures are covered by the [repository license](../LICENSE). The underlying provider files are acquired separately and retain their own terms. Cite the inputs used for your run.

- **ERA5:** Contains modified Copernicus Climate Change Service information. The saved experiments use temperature and specific humidity from the [ERA5 hourly pressure-level data](https://doi.org/10.24381/cds.bd0915c6), Copernicus Climate Data Store, at 0° latitude, 0° longitude on 2024-01-15 at 12:00 UTC. The notebook authors are responsible for their use of these data. See the [dataset and license](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels).
- **HITRAN:** The line files were acquired through HAPI with bundled partition functions. The acquisition records label the database `current` rather than identifying a fixed edition. Follow the [HITRAN citation policy](https://hitran.org/citepolicy/) for the edition used. For HITRAN2024, see [Gordon et al. (2026)](https://doi.org/10.1016/j.jqsrt.2026.109807). The saved label alone does not establish that edition.
- **Additional references:** The inputs include [AER MT_CKD 4.3](https://github.com/AER-RC/MT_CKD_H2O/tree/4.3) water coefficients, LASP LISIRD TSIS-1 HSRS solar irradiance (`tsis1_hsrs_p025nm`), the MIPAS 2001 equatorial daytime profile, [ozone data from Serdyuchenko, Gorshelev, Weber and Burrows](https://zenodo.org/records/5793207) and University of Bremen SCIAMACHY cross sections for SO₂ and NO₂.
- **Toulouse geometry:** The epoch, location, altitude and ground speed derive from USSPACECOM `GP_HISTORY` elements obtained through Space-Track and processed with Skyfield. The notebook uses the ground speed as a prescribed eastward platform speed and schedules frames from the predicted motion of the field centre on WGS84. The scan is a simulation with a fixed optical orientation in the terrestrial frame.
