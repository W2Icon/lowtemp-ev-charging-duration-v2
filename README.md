# Fast Charging Duration Prediction in Low-Temperature Conditions with Limited Data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24964393.svg)](https://doi.org/10.5281/zenodo.24964393)

Code and data for the manuscript submitted to *IEEE Transactions on Transportation Electrification*.

The proposed taper-aware two-stage framework predicts the fast charging duration at plug-in. It reconstructs the SOC-indexed power profile with separate pre-taper and post-taper power models, predicts the taper onset from the initial conditions and a yearly SOH estimate, and integrates the duration over 1% SOC steps. It is validated on 608 fast charging segments (577 evaluated) from four EVs operated in Shenyang, China, over the winters of 2023 and 2024.

## Data

| Path | Content |
|---|---|
| `data1/{16,19,2,9}_charge.csv` | Raw CAN-bus charging records of the four vehicles (one record every 10 s, 30 s for Veh. 1) |
| `data1/*_charge_clean.csv` | Cleaned charging segments (output of `data_cleaning.py`) |
| `shenyang_weather.xlsx` | 3-hourly weather records of Shenyang (ambient temperature in column `T`) |

Vehicle IDs map to the paper labels as 16 → Veh. 1, 19 → Veh. 2, 2 → Veh. 3, 9 → Veh. 4.
Charging power is computed as P = |U·I| / 1000 (kW) from the pack voltage `vol` and current `curr` (column `p`).

## Setup

Python 3.9 or later.

```bash
pip install -r requirements.txt
```

`torch` is only needed for the TFT benchmark (`run_tft_cv.py` and the Table VII scripts), which runs in a subprocess. `xgboost` and `psutil` are optional.

## Reproducing the paper

Run all commands from this folder. Results are written as CSV files (`utf-8-sig`) to the current directory or to the result folders named in each script. `SEED = 42` is used throughout.

```bash
# 1. Preprocessing (Section II): cleaning, charger power rating, ambient temperature, capacity
python main.py --steps clean,tier,capacity

# 2. Comparison with benchmark models (Section IV-A, Table VII)
python per_vehicle_fold_avg.py       # per-vehicle per-fold averages of RMSE and MAPE
python run_balanced_cv.py            # pooled results and fold balance under the same folds
python summarize_folds.py            # per-fold results and predicted power profiles

# 3. Ablation of the two-stage structure and the SOH feature (Section IV-C, Table VIII)
python run_ablation_cv.py
python run_ablation_cv.py --with-aging   # adds the past-only SOH row (C+soh_roll)

# 4. Ambient temperature (Section V-B, Fig. 2 statistics, Table IX)
python run_ambient_ablation.py

# 5. Deployment cost (Section V-C, Table X)
python measure_deployment_footprint.py
python benchmark_deployment_runtime.py   # single-thread runtime, measured on an Apple M4 Pro (macOS) for the paper
```

All results in the paper use vehicle-stratified, segment-grouped five-fold cross-validation (`chargepred/folds.py`, Fig. 6). The single-method runners `run_taper_cv.py` (proposed, oracle taper onset, single-stage), `run_baseline_cv.py` and `run_tft_cv.py` use plain segment-grouped `GroupKFold(5)` and are provided for quick experiments.

## Results

The `results/` folder holds the outputs behind the paper, as written by the scripts above.

| Folder | Script | Paper |
|---|---|---|
| `results/preprocessing/` | `main.py` | Section II (charger power rating, ambient temperature, usable capacity) |
| `results/comparison/` | `per_vehicle_fold_avg.py`, `run_balanced_cv.py` | Table VII |
| `results/fold_predictions/` | `summarize_folds.py` | Figs. 7–9 (segment-level predictions) |
| `results/ablation/` | `run_ablation_cv.py` (`aging_variants/`: `--with-aging`) | Table VIII |
| `results/ambient/` | `run_ambient_ablation.py` | Fig. 2 statistics, Table IX |
| `results/deployment/` | `measure_deployment_footprint.py`, `benchmark_deployment_runtime.py` | Table X |

The preprocessing step also writes `tier_classification.csv`, `segment_temperature.csv`, `capacity_samples.csv` and `capacity_summary.csv` to this folder, where `chargepred` reads them. In the prediction files, `duration_true_min` is the ground-truth duration t_chg, `duration_pred_min` the predicted duration, and `taper_onset_pred` the predicted taper onset (SOC, %). Ablation arms: `A_single_stage` (single-stage), `C0_two_stage_no_SOH` (two-stage without SOH), `C_proposed` (proposed), `D_oracle_onset` (detected taper onset), and with `--with-aging` `C+soh_roll` (past-only SOH, Table VIII) and `C+days` (elapsed days, not reported in the paper).

## Figures

| Script | Figure |
|---|---|
| `make_cleaning_example_fig.py` | Fig. 1, data cleaning examples |
| `fig_temp_correlation_4veh.py` | Fig. 2, initial battery temperature against ambient temperature |
| `make_taper_schematic_real.py` | Fig. 5, taper onset and the two charging stages |
| `fig_cv_scheme.py` | Fig. 6, cross-validation scheme |

The framework diagrams (Figs. 3 and 4) were drawn by hand. The error-analysis figures (Figs. 7–9) were plotted with separate scripts that are not included, from the segment-level predictions written by `summarize_folds.py`.

## Code layout

| Path | Role |
|---|---|
| `data_cleaning.py` | Segment cleaning: low power tail trimming, AC slow charging and short segment removal |
| `tier_classification.py`, `phase_point_detection.py` | Charger power rating and taper-onset detection |
| `capacity_estimation.py` | Usable battery capacity and ambient temperature alignment |
| `chargepred/samples.py` | SOC-indexed point-wise discretization |
| `chargepred/taper.py` | Taper-aware two-stage model and cross-validation |
| `chargepred/aging.py` | Yearly SOH feature for the taper-onset regressor |
| `chargepred/folds.py` | Vehicle-stratified, segment-grouped K-fold splitter |
| `chargepred/baseline.py`, `chargepred/tft.py`, `chargepred/tft_worker.py` | Direct regression (RF, MLR, LightGBM) and TFT benchmarks |

## License

MIT, see `LICENSE`.
