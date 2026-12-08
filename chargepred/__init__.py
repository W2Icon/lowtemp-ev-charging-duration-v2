"""chargepred: SOC-indexed charging-duration prediction package.

config     global settings (SOC step, folds, features, model parameters, paths)
data       loaders for cleaned segments, ambient temperature, capacity, charger rating
normalizer power normalization (charger utilization) and optional feature scaling
models     pluggable gradient-boosting regressors
samples    point-wise discretization: segment -> SOC-indexed samples + segment metadata
taper      taper-aware two-stage framework and cross-validation (proposed model)
aging      SOH features for the taper-onset regressor
folds      vehicle-stratified, segment-grouped K-fold splitter
baseline   direct duration regression benchmarks (RF, MLR, LightGBM)
tft        TFT profile benchmark (runs in a torch subprocess, tft_worker.py)
"""
from . import (config, data, normalizer, models, samples, taper,  # noqa: F401
               aging, folds, baseline)
