"""TFT profile benchmark (Section III-F).

The Temporal Fusion Transformer predicts the whole SOC-indexed C-rate profile from the
first observed power point(s) and static inputs, and the duration is integrated in the
same way as for the proposed model. Folds and evaluation set are shared with the
proposed model. Early stopping uses an inner split of the training fold only.
Training runs in a torch subprocess (tft_worker.py) to avoid an OpenMP conflict with
LightGBM.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import config
from .baseline import report, report_by_vehicle  # noqa: F401

GRID = 101
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tft_worker.py')


def _build_sessions(samples: pd.DataFrame, meta: pd.DataFrame,
                    e_cap: dict) -> dict:
    tcol = config.TFT_TEMP_FEATURE
    mix = meta.set_index('seg_uid')
    out = {}
    for sid, g in samples.groupby('seg_uid'):
        m = mix.loc[sid]
        socs = g['soc'].to_numpy().astype(int)
        crate = g[config.TARGET].to_numpy().astype(float) * float(m['y_to_crate'])
        valid = (socs >= 0) & (socs <= 100)
        grid = np.zeros(GRID, np.float32)
        mpad = np.zeros(GRID, np.float32)
        grid[socs[valid]] = crate[valid]
        mpad[socs[valid]] = 1.0
        statics = np.array([float(m['init_soc']), float(m['tier_crate']),
                            float(m[tcol]), float(e_cap[m['veh']])], np.float32)
        out[sid] = (grid, mpad, statics)
    return out


def _stack(sessions: dict, seg_ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.stack([sessions[s][0] for s in seg_ids])
    M = np.stack([sessions[s][1] for s in seg_ids])
    S = np.stack([sessions[s][2] for s in seg_ids])
    return X, M, S


def _predict_fold(sessions, train_segs, inner_va_segs, eval_segs, params) -> np.ndarray:
    Xtr, Mtr, Str = _stack(sessions, train_segs)
    Vtr = np.array([s in inner_va_segs for s in train_segs], np.float32)
    Xva, Mva, Sva = _stack(sessions, eval_segs)
    with tempfile.TemporaryDirectory() as td:
        inp, outp = os.path.join(td, 'in.npz'), os.path.join(td, 'out.npz')
        np.savez(inp, Xtr=Xtr, Mtr=Mtr, Str=Str, Vtr=Vtr, Xva=Xva, Mva=Mva, Sva=Sva)
        env = dict(os.environ, KMP_DUPLICATE_LIB_OK='TRUE')
        r = subprocess.run([sys.executable, _WORKER, inp, outp, json.dumps(params)],
                           env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f'tft_worker failed ({r.returncode}): {r.stderr[-800:]}')
        return np.load(outp)['pred']


def _integrate(m, crate_grid: np.ndarray) -> float:
    socs = np.arange(int(m.init_soc), int(m.target_soc) + 1)
    cr = np.maximum(crate_grid[socs], config.EPS)
    band = socs < int(m.target_soc)
    return float(np.sum(config.SOC_FRAC / cr[band]) * 60.0)


def run_cv(samples: pd.DataFrame, meta: pd.DataFrame, e_cap: dict,
           n_known: int | None = None, splitter=None):
    """Five-fold CV of the TFT benchmark. Returns (fold_metrics, seg_pred)."""
    params = dict(config.TFT_PARAMS)
    params['n_known'] = int(n_known if n_known is not None else config.TFT_N_KNOWN)
    sessions = _build_sessions(samples, meta, e_cap)

    groups = samples['seg_uid'].to_numpy()
    fold_rows, seg_rows = [], []
    gkf = splitter or GroupKFold(n_splits=config.N_SPLITS)
    for k, (tr_idx, va_idx) in enumerate(gkf.split(samples, groups=groups), 1):
        train_segs = list(np.unique(groups[tr_idx]))
        val_segs = np.unique(groups[va_idx])

        tr_samp = samples.iloc[tr_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=config.INNER_VAL_RATIO,
                                random_state=config.SEED)
        _, in_va = next(gss.split(tr_samp, groups=tr_samp['seg_uid']))
        inner_va_segs = set(np.unique(tr_samp['seg_uid'].to_numpy()[in_va]))

        meta_val = meta[meta['seg_uid'].isin(val_segs)
                        & ~meta['is_phantom']].reset_index(drop=True)
        eval_segs = meta_val['seg_uid'].tolist()

        pred = _predict_fold(sessions, train_segs, inner_va_segs, eval_segs, params)

        t_pred = np.array([_integrate(m, pred[i])
                           for i, m in enumerate(meta_val.itertuples(index=False))])
        t_true = meta_val['t_true_min'].to_numpy()
        rmse = float(np.sqrt(np.mean((t_pred - t_true) ** 2)))
        mape = float(np.mean(np.abs(t_pred - t_true) / t_true))
        fold_rows.append({'fold': k, 'method': 'tft', 'n_train_segments': len(train_segs),
                          'n_eval_segments': len(meta_val), 'RMSE_min': rmse, 'MAPE': mape})
        seg_rows.append(meta_val.assign(fold=k, method='tft',
                                        duration_pred_min=t_pred, duration_true_min=t_true))
        print(f"  Fold {k}: RMSE {rmse:.2f} min | MAPE {mape:.2%} "
              f"(train {len(train_segs)} / evaluate {len(meta_val)} segments)", flush=True)

    fold_metrics = pd.DataFrame(fold_rows)
    seg_pred = pd.concat(seg_rows, ignore_index=True)
    return fold_metrics, seg_pred
