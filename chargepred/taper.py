"""Taper-aware two-stage framework and five-fold CV (Sections III-D to III-F).

The profile is split at the taper onset s*. The pre-taper model M1 and the post-taper
model M2 (LightGBM) predict the charger utilization over SOC, and the taper-onset
regressor g predicts s* at plug-in. The duration is then integrated over 1% SOC steps.

Taper-onset methods (run_taper_cv.py --method):
  rf           RF regressor on the initial conditions (+ yearly SOH), the proposed model
  true         detected taper onset (oracle upper bound in the ablation)
  single       single power model without split (single-stage ablation)

No leakage: the power models and g are fitted on the training segments of each outer
fold only. SOC-artifact segments are used for training but not for evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import config
from .models import make_regressor
from .normalizer import Normalizer


def _fit_power(samp_tr, samp_iv, fcols, norm, model_name):
    """Fit one power model, with early stopping on the inner validation samples."""
    if len(samp_tr) == 0:
        samp_tr = samp_iv
    if len(samp_iv) == 0:
        samp_iv = samp_tr
    X_tr = norm.transform_feat(samp_tr[fcols])
    y_tr = samp_tr[config.TARGET].to_numpy()
    X_iv = norm.transform_feat(samp_iv[fcols])
    y_iv = samp_iv[config.TARGET].to_numpy()
    return make_regressor(model_name).fit(X_tr, y_tr, eval_set=(X_iv, y_iv))


def taper_truth(df: pd.DataFrame) -> dict:
    """seg_uid -> detected taper onset s* (NaN when no taper is detected)."""
    from phase_point_detection import detect_session
    return {sid: (detect_session(g).taper_onset_soc or np.nan)
            for sid, g in df.groupby('seg_uid')}


def attach_taper(samples: pd.DataFrame, meta: pd.DataFrame,
                 df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tap = taper_truth(df)
    meta = meta.copy()
    meta['taper_soc_true'] = meta['seg_uid'].map(tap)
    samples = samples.merge(meta[['seg_uid', 'taper_soc_true']],
                            on='seg_uid', how='left')
    return samples, meta


def _regime(samp: pd.DataFrame) -> np.ndarray:
    """Sample stage label: 0 = pre-taper, 1 = post-taper."""
    thr = samp['taper_soc_true'].fillna(np.inf).to_numpy()
    return (samp['soc'].to_numpy() >= thr).astype(int)


def _integrate(m, ts: int, m0, m1, norm: Normalizer) -> float:
    """Integrate the duration (min) over 1% SOC steps with M1 before and M2 after the split."""
    socs = np.arange(int(m.init_soc), int(m.target_soc) + 1)
    feat = pd.DataFrame({'init_soc': m.init_soc, 'init_max_temp': m.init_max_temp,
                         'ambient_temp': m.ambient_temp, 'tier_crate': m.tier_crate,
                         'soc': socs})
    Xf = norm.transform_feat(feat[config.FEATURES])
    cr = np.empty(len(socs))
    st = socs >= ts
    if (~st).any():
        cr[~st] = m0.predict(Xf[~st])
    if st.any():
        cr[st] = m1.predict(Xf[st])
    # convert predicted utilization to C-rate: Cr(s) = y(s) * P_rated / E_cap
    cr = np.maximum(cr * m.y_to_crate, config.EPS)
    band = socs < int(m.target_soc)
    return float(np.sum(config.SOC_FRAC / cr[band]) * 60.0)


def _clip(m, ts) -> int:
    return int(np.clip(round(float(ts)), m.init_soc, m.target_soc))


def _fit_rf(ctx):
    """Proposed taper-onset regressor g: RF on the initial conditions (+ aging feature)."""
    from .aging import split_features
    feats = split_features(ctx.get('aging'))
    seg = ctx['seg_tr'].dropna(subset=['taper_soc_true'])
    rf = RandomForestRegressor(**ctx['rf_params'])
    rf.fit(seg[feats].to_numpy(float), seg['taper_soc_true'].to_numpy())
    return lambda m: _clip(m, rf.predict(
        np.array([[getattr(m, f) for f in feats]], float))[0])


def _fit_true(ctx):
    """Oracle: the detected taper onset (or SOC_f when there is no taper)."""
    def predict(m):
        t = m.taper_soc_true
        return _clip(m, t) if t == t else int(m.target_soc)
    return predict


def _fit_single(ctx):
    """Single-stage ablation: one power model, the split is irrelevant."""
    return lambda m: int(m.target_soc)


METHOD_FITTERS = {'rf': _fit_rf, 'true': _fit_true, 'single': _fit_single}


def run_cv(samples: pd.DataFrame, meta: pd.DataFrame, e_cap: dict,
           method: str | None = None, model_name: str | None = None,
           splitter=None, aging: str | None = 'default'):
    """Five-fold CV of the two-stage model. Returns (fold_metrics, seg_pred).

    splitter replaces the default outer GroupKFold (the paper uses
    StratifiedByVehicleGroupKFold). aging selects the aging feature of g; the default
    uses config.TAPER_AGING ('soh_year'), and None gives the initial conditions only.
    """
    method = method or config.TAPER_METHOD
    if method not in METHOD_FITTERS:
        raise ValueError(f'unknown method: {method} (choose from {config.TAPER_METHODS})')
    groups = samples['seg_uid'].to_numpy()
    if aging == 'default':
        aging = config.TAPER_AGING if method == 'rf' else None
    if aging is not None:
        if aging not in config.AGING_VARIANTS or method != 'rf':
            raise ValueError(f'aging={aging} requires method=rf and one of {config.AGING_VARIANTS}')
        from . import aging as ag
        if aging in ('days', 'soh_roll') and config.AGING_COL[aging] not in meta:
            meta = ag.add_static(meta, e_cap)
        win_caps = ag.load_window_caps() if aging == 'soh_year' else None

    fold_rows, seg_rows = [], []
    gkf = splitter or GroupKFold(n_splits=config.N_SPLITS)
    for k, (tr_idx, va_idx) in enumerate(gkf.split(samples, groups=groups), 1):
        tr_samp = samples.iloc[tr_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=config.INNER_VAL_RATIO,
                                random_state=config.SEED)
        in_tr, in_va = next(gss.split(tr_samp, groups=tr_samp['seg_uid']))
        tr, iv = tr_samp.iloc[in_tr], tr_samp.iloc[in_va]

        norm = Normalizer(e_cap)
        norm.fit(tr[config.FEATURES].to_numpy())

        # pre-taper and post-taper power models, trained with the detected taper onset
        rt, ri = _regime(tr), _regime(iv)
        m0 = _fit_power(tr[rt == 0], iv[ri == 0], config.FEATURES, norm, model_name)
        m1 = _fit_power(tr[rt == 1], iv[ri == 1], config.FEATURES, norm, model_name)
        if method == 'single':  # single-stage ablation: one power model over the whole SOC range
            m0 = m1 = _fit_power(tr, iv, config.FEATURES, norm, model_name)

        train_segs = np.unique(groups[tr_idx])
        val_segs = np.unique(groups[va_idx])
        seg_tr = meta[meta['seg_uid'].isin(train_segs)]
        meta_val = meta[meta['seg_uid'].isin(val_segs)
                        & ~meta['is_phantom']].reset_index(drop=True)
        if aging == 'soh_year':  # yearly SOH from the training segments of this fold only
            mp = ag.soh_year_map(train_segs, win_caps)
            seg_tr = ag.apply_soh_year(seg_tr, mp)
            meta_val = ag.apply_soh_year(meta_val, mp)

        ctx = dict(seg_tr=seg_tr, rf_params=dict(config.RF_TAPER_PARAMS), aging=aging)
        predict_split = METHOD_FITTERS[method](ctx)

        t_pred, splits, mae = np.zeros(len(meta_val)), np.zeros(len(meta_val)), []
        for i, m in enumerate(meta_val.itertuples(index=False)):
            ts = predict_split(m)
            splits[i] = ts
            t_pred[i] = _integrate(m, ts, m0, m1, norm)
            if m.taper_soc_true == m.taper_soc_true and method != 'single':
                mae.append(abs(ts - m.taper_soc_true))
        t_true = meta_val['t_true_min'].to_numpy()
        rmse = float(np.sqrt(np.mean((t_pred - t_true) ** 2)))
        mape = float(np.mean(np.abs(t_pred - t_true) / t_true))
        fold_rows.append({'fold': k, 'method': method, 'n_train_segments': len(train_segs),
                          'n_eval_segments': len(meta_val), 'RMSE_min': rmse,
                          'MAPE': mape,
                          'taper_onset_MAE': float(np.mean(mae)) if mae else np.nan})
        seg_rows.append(meta_val.assign(fold=k, method=method, taper_onset_pred=splits,
                                        duration_pred_min=t_pred, duration_true_min=t_true))

    fold_metrics = pd.DataFrame(fold_rows)
    seg_pred = pd.concat(seg_rows, ignore_index=True)
    return fold_metrics, seg_pred


def report(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        'metric': ['RMSE (min)', 'MAPE', 'taper_onset_MAE'],
        'mean': [fold_metrics['RMSE_min'].mean(), fold_metrics['MAPE'].mean(),
                 fold_metrics['taper_onset_MAE'].mean()],
        'std': [fold_metrics['RMSE_min'].std(), fold_metrics['MAPE'].std(),
                   fold_metrics['taper_onset_MAE'].std()],
    })
