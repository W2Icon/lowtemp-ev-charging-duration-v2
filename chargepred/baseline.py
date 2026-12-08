"""Direct duration regression benchmarks (Section III-F).

Each segment is one sample described by its initial conditions (config.BASELINE_FEATURES,
including the target SOC), and the target is the ground-truth duration t_chg in minutes.
No power profile is reconstructed.

Methods: 'rf' (random forest), 'linear' (MLR), 'lgbm' (LightGBM with early stopping on
an inner validation split of the training fold).

The folds and the evaluation set (validation segments without SOC artifacts) are the
same as for the proposed model, so the comparison is fair and leakage-free.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import config
from .models import make_regressor


def _fit_rf(Xtr, ytr, Xiv, yiv):
    return RandomForestRegressor(**config.BASELINE_RF_PARAMS).fit(Xtr, ytr)


def _fit_linear(Xtr, ytr, Xiv, yiv):
    return LinearRegression().fit(Xtr, ytr)


def _fit_lgbm(Xtr, ytr, Xiv, yiv):
    return make_regressor('lgbm').fit(Xtr, ytr, eval_set=(Xiv, yiv))


METHOD_FITTERS = {'rf': _fit_rf, 'linear': _fit_linear, 'lgbm': _fit_lgbm}
_NEEDS_INNER = {'lgbm'}


def run_cv(samples: pd.DataFrame, meta: pd.DataFrame,
           method: str | None = None, splitter=None):
    """Five-fold CV of direct duration regression. Returns (fold_metrics, seg_pred).

    splitter replaces the default outer GroupKFold, for example with
    StratifiedByVehicleGroupKFold.
    """
    method = method or config.BASELINE_METHOD
    if method not in METHOD_FITTERS:
        raise ValueError(f'unknown method: {method} (choose from {config.BASELINE_METHODS})')
    feats = config.BASELINE_FEATURES
    meta_ix = meta.set_index('seg_uid')

    def _xy(seg_ids):
        sub = meta_ix.loc[seg_ids]
        return sub[feats].to_numpy(float), sub['t_true_min'].to_numpy()

    groups = samples['seg_uid'].to_numpy()
    fold_rows, seg_rows = [], []
    gkf = splitter or GroupKFold(n_splits=config.N_SPLITS)
    for k, (tr_idx, va_idx) in enumerate(gkf.split(samples, groups=groups), 1):
        train_segs = np.unique(groups[tr_idx])
        val_segs = np.unique(groups[va_idx])

        tr_samp = samples.iloc[tr_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=config.INNER_VAL_RATIO,
                                random_state=config.SEED)
        in_tr, in_va = next(gss.split(tr_samp, groups=tr_samp['seg_uid']))
        tr_g = tr_samp['seg_uid'].to_numpy()
        inner_tr_segs = np.unique(tr_g[in_tr])
        inner_va_segs = np.unique(tr_g[in_va])

        Xiv, yiv = _xy(inner_va_segs)
        if method in _NEEDS_INNER:
            Xtr, ytr = _xy(inner_tr_segs)
        else:
            Xtr, ytr = _xy(train_segs)
        model = METHOD_FITTERS[method](Xtr, ytr, Xiv, yiv)

        # evaluate on validation segments without SOC artifacts
        meta_val = meta[meta['seg_uid'].isin(val_segs)
                        & ~meta['is_phantom']].reset_index(drop=True)
        t_pred = model.predict(meta_val[feats].to_numpy(float))
        t_true = meta_val['t_true_min'].to_numpy()
        rmse = float(np.sqrt(np.mean((t_pred - t_true) ** 2)))
        mape = float(np.mean(np.abs(t_pred - t_true) / t_true))
        fold_rows.append({'fold': k, 'method': method, 'n_train_segments': len(train_segs),
                          'n_eval_segments': len(meta_val), 'RMSE_min': rmse, 'MAPE': mape})
        seg_rows.append(meta_val.assign(fold=k, method=method,
                                        duration_pred_min=t_pred, duration_true_min=t_true))

    fold_metrics = pd.DataFrame(fold_rows)
    seg_pred = pd.concat(seg_rows, ignore_index=True)
    return fold_metrics, seg_pred


def report(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        'metric': ['RMSE (min)', 'MAPE'],
        'mean': [fold_metrics['RMSE_min'].mean(), fold_metrics['MAPE'].mean()],
        'std': [fold_metrics['RMSE_min'].std(), fold_metrics['MAPE'].std()],
    })


def report_by_vehicle(seg_pred: pd.DataFrame) -> pd.DataFrame:
    err = seg_pred['duration_pred_min'] - seg_pred['duration_true_min']
    g = seg_pred.assign(_se=err ** 2,
                        _ape=err.abs() / seg_pred['duration_true_min'])
    rows = [{'vehicle': veh, 'n_eval_segments': len(gg),
             'RMSE_min': float(np.sqrt(gg['_se'].mean())),
             'MAPE': float(gg['_ape'].mean())}
            for veh, gg in g.groupby('veh')]
    return pd.DataFrame(rows)
