# TS-Ocean

**Joint temperature and salinity structural correction for tropical Pacific barrier-layer forecasts**

[中文说明](README_zh.md) · [Experiment workflow](docs/EXPERIMENTS.md) · [Input formats](docs/DATA_FORMAT.md) · [MIT license](LICENSE)

TS-Ocean is the research code for *Improving Medium-Range Forecasts of Tropical Pacific Barrier Layers by Learning Thermohaline Structure*. A residual column convolutional neural network corrects temperature and salinity from a shared three-dimensional forecast model. Its structural objective adds density, stratification, layer-depth, and static-stability targets to a matched state-only objective.

The repository contains the forecasting and correction implementations, numerical controls, data-preparation code, evaluation, paired statistical analysis, and quantitative plotting scripts used in the study.

## Study at a glance

- **Domain:** western and central tropical Pacific; 0.5-degree horizontal grid.
- **Forecast leads:** 1, 3, 5, 7, and 10 days.
- **Inputs and references:** GLORYS ocean reanalysis, CRA5 atmospheric inputs, and EN4 temperature and salinity profiles.
- **Main diagnostics:** temperature and salinity errors, buoyancy frequency squared (N²), mixed-layer depth (MLD), isothermal-layer depth (ILD), and barrier-layer thickness (BLT).
- **Comparisons:** raw and persistence forecasts, profile stabilization and mixing controls, state-only correction, and structural correction.

Three seeds per learned corrector are averaged as **scores**, not as ensemble forecasts. The upstream forecast is frozen before correction fitting. This repository covers the single-forecast paper experiments; diffusion ensemble generation and forecast–assimilation cycling belong to separate work.

## Get the code

```bash
git clone https://github.com/Libx2000/TS-Ocean.git
cd TS-Ocean
```

There are two ways to use the code: reproduce the paper's result calculations from the compact results archive, or train and evaluate models using the full prepared input data.

## Reproduce figures, tables, and confidence intervals

This route needs Python 3.11 and the companion compact results archive, without GPU training or model weights.

**Companion data record:** the prepared archive is named `TS-Ocean_Zenodo_20261210.zip`; its Zenodo DOI is pending. Extract it as a sibling directory of this repository, or substitute its location for `--data` below.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-reproduce.txt

python scripts/verify_release.py --data ../TS-Ocean_Zenodo_20261210
python scripts/rebuild_results.py --data ../TS-Ocean_Zenodo_20261210 --output outputs/rebuilt_tables
python scripts/export_tables.py --data ../TS-Ocean_Zenodo_20261210 --output outputs/table_views
python scripts/reproduce_figures.py --data ../TS-Ocean_Zenodo_20261210 --output outputs/figures
python scripts/recompute_primary.py --data ../TS-Ocean_Zenodo_20261210
```

The commands rebuild 20 aggregate tables, export numeric views for the three main and eight supplementary tables, recreate seven quantitative main figures and Figures S1–S2, and rerun the original 5,000-replicate primary bootstrap. Figure 1 is the static framework schematic copied from the results archive. Platform aliases preserve the grouping used in resampling. The 99.5% intervals adjust ten endpoints separately within each period.

The archived plotting filenames retain their original figure IDs. The current manuscript uses the following order:

| Manuscript figure | Output/archive ID | Content |
|---|---|---|
| 1 | Figure1 | Forecast and correction framework |
| 2 | Figure2 | Forecast skill across lead times |
| 3 | Figure7 | Barrier-layer spatial structure and regional/threshold comparisons |
| 4 | Figure8 | Seasonal BLT error maps |
| 5 | Figure3 | Paired confidence intervals and EN4 comparison |
| 6 | Figure4 | MLD, ILD, and barrier-presence errors |
| 7 | Figure5 | Vertical stratification errors and temperature–salinity error decomposition |
| 8 | Figure6 | Profile-adjustment controls |

Curve smoothing in the spatial/regional figure is a visual guide through the five evaluated leads. Map values remain on the native grid without spatial interpolation. Font appearance can vary across systems; the plotting scripts fall back to DejaVu Sans when Arial or Helvetica is unavailable.

## Train and evaluate models

Full experiments require prepared ocean and atmospheric fields, EN4 profiles, sufficient storage, and a suitable GPU. The compact results archive excludes the full 1993–2023 input archive, training caches, and model weights.

The original training environment used Python 3.11, PyTorch 2.7.1+cu128, NumPy 1.26.4, pandas 2.2.3, xarray 2024.11.0, netCDF4 1.7.2, and GSW 3.6.19. Install a PyTorch/CUDA build compatible with your hardware, then install the scientific dependencies:

```bash
python -m pip install -r requirements-training.txt
python scripts/configure.py \
  --prepared /data/TS-Ocean/prepared_v1 \
  --cache /data/TS-Ocean/cache_highres \
  --legacy-run /data/TS-Ocean/legacy_v1_run \
  --output /data/TS-Ocean/paper_run \
  --en4 /data/EN4
python scripts/run.py check
python -m pytest tests/test_physics.py -q
```

These are example paths. Choose a new output directory for a new run. The complete data contract and stage sequence, including the required review receipts, are documented in [DATA_FORMAT.md](docs/DATA_FORMAT.md) and [EXPERIMENTS.md](docs/EXPERIMENTS.md).

| Stage | Years |
|---|---|
| Forecast fitting and normalization | 1993–2012 |
| Forecast selection | 2013 |
| Correction fitting using out-of-sample upstream predictions | 2014–2017 |
| Correction selection | 2018 |
| Retrospective evaluation | 2019–2020 |
| Later retrospective evaluation | 2021–2023 |

### Supercomputer submission

```bash
# Submit one stage at a time, following docs/EXPERIMENTS.md.
bash slurm/submit.sh STAGE
```

The supplied launchers use `yhbatch` and `yhrun`, partition `5090`, and Conda environment `tsocean`. Each invocation submits one allocation with internal CPU parallelism. The faulty node `node-5090-2` is excluded by default. Set `TS_CONDA_SH`, `TS_PARTITION`, `TS_ACCOUNT`, `TS_CPUS`, `TS_WORKERS`, `TS_GPUS`, `TS_MEM`, and `TS_WALLTIME` for your cluster. `TS_BATCH` and `TS_RUNNER` select alternative scheduler commands. The launchers do not submit job arrays or automatic chains of follow-up jobs.

## Repository structure

```text
core/tsexp/          Correction models, fitting, evaluation, and summaries
compat/forecast/    Shared forecast model, cache, and TEOS-10 dependencies
compat/diagnostics/ Numerical controls and statistical diagnostics
preprocessing/      Data processing within a single allocation
configs/            Portable paper configuration and input examples
analysis/           Quantitative plots and case-field extraction
scripts/            Configuration, reproduction, and verification commands
slurm/              yhbatch/yhrun launchers
tests/              Physics, gradient, and control checks
assets/             Natural Earth geographic context
provenance/         Source fingerprints and experimental design
docs/               Data formats and workflow details
```

Compatibility modules contain dependencies used by the paper experiments. Their scientific implementations are retained; [provenance/source_files.json](provenance/source_files.json) records the source-to-release mapping.

## Data sources and licensing

- **GLORYS:** [Copernicus Marine](https://marine.copernicus.eu/); [product description](https://doi.org/10.3389/feart.2021.698876).
- **CRA5 / ERA5:** [CRA5 decoder](https://github.com/taohan10200/CRA5); [CRA5 description](https://doi.org/10.1038/s41597-026-07381-2); [ERA5 description](https://doi.org/10.1002/qj.3803).
- **EN4:** [Met Office Hadley Centre](https://www.metoffice.gov.uk/hadobs/en4/); [dataset description](https://doi.org/10.1002/2013JC009067).
- **Natural Earth:** public-domain land polygons; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Code is released under the [MIT license](LICENSE). The companion derived-results archive uses **CC BY 4.0**. Original datasets and the external CRA5 decoder retain their own terms. Raw data, model weights, training caches, operational logs, and manuscript files are excluded from this code release.

## Citation

See [CITATION.md](CITATION.md). Cite the repository URL and the exact commit used until version-specific software and result-data DOIs are available.
