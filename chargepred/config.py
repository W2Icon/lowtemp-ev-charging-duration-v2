"""Global configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data1'
SEGMENT_TEMP_CSV = ROOT / 'segment_temperature.csv'
CAPACITY_CSV = ROOT / 'capacity_summary.csv'
TIER_CSV = ROOT / 'tier_classification.csv'
VEHICLES = ('2', '9', '16', '19')

SOC_STEP = 1  # SOC grid step Delta s (%)
SOC_FRAC = 0.01
N_SPLITS = 5  # outer folds
INNER_VAL_RATIO = 0.2  # share of each training fold used for early stopping
EPS = 1e-6  # lower bound on power to avoid division by zero
USE_FEATURE_SCALING = False
SEED = 42
# SOC artifact: |segment energy / Delta SOC / E_cap - 1| > 15%.
# SOC-artifact segments are used for training but excluded from evaluation.
PHANTOM_DEV = 0.15

# tier_crate is the C-rate ceiling c_max = P_rated / E_cap.
FEATURES = ['init_soc', 'init_max_temp', 'ambient_temp', 'tier_crate', 'soc']
# Label y = mean power in the SOC interval / P_rated, the charger utilization in [0, 1].
# It is converted back to C-rate with P_rated / E_cap before the duration integration.
TARGET = 'y'

MODEL_NAME = 'lgbm'
LGBM_PARAMS = dict(n_estimators=2000, learning_rate=0.05, num_leaves=63,
                   min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                   random_state=SEED, verbose=-1)
EARLY_STOPPING_ROUNDS = 100

# Taper-aware two-stage model (run_taper_cv.py, taper.py); 'rf' is the proposed method.
TAPER_METHOD = 'rf'
TAPER_METHODS = ('rf', 'true', 'single')  # proposed, oracle taper onset, single-stage ablation
TAPER_INIT_FEATURES = ['init_soc', 'init_max_temp', 'ambient_temp', 'tier_crate']
AGING_VARIANTS = ('days', 'soh_year', 'soh_roll')
AGING_COL = {'days': 't_days', 'soh_year': 'soh_year', 'soh_roll': 'soh_roll'}
TAPER_AGING = 'soh_year'  # main configuration: yearly SOH added to the taper-onset regressor (None = initial conditions only)

# RF taper-onset regressor g (fixed, untuned hyperparameters)
RF_TAPER_PARAMS = dict(n_estimators=300, max_depth=None, min_samples_leaf=1,
                       random_state=SEED, n_jobs=-1)

# Direct duration regression benchmarks (run_baseline_cv.py, baseline.py).
# The target SOC is a feature because the proposed model integrates from SOC_0 to SOC_f.
BASELINE_METHOD = 'rf'
BASELINE_METHODS = ('rf', 'linear', 'lgbm')
BASELINE_FEATURES = ['init_soc', 'target_soc', 'init_max_temp',
                     'ambient_temp', 'tier_crate']
BASELINE_RF_PARAMS = dict(n_estimators=300, max_depth=None, min_samples_leaf=1,
                          random_state=SEED, n_jobs=-1)

# TFT profile benchmark (run_tft_cv.py, tft.py, tft_worker.py).
# TFT observes the first TFT_N_KNOWN power points, while the proposed model observes none.
TFT_TEMP_FEATURE = 'ambient_temp'
TFT_N_KNOWN = 1  # number of observed power points at inference
TFT_PARAMS = dict(state_size=32, lstm_layers=1, mha_layers=1, num_heads=4,
                  dropout=0.1, batch_size=64, max_lr=1e-3, epochs=100,
                  grad_clip=1.0, known_ratio_min=0.10, known_ratio_max=0.99,
                  alpha=0.1, patience=20, val_ratio=INNER_VAL_RATIO, seed=SEED)
