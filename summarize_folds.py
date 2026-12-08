"""Per-fold results under vehicle-stratified five-fold CV, with predicted and measured
SOC-indexed power profiles of the proposed model for each validation segment.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['PingFang HK']
plt.rcParams['axes.unicode_minus'] = False

from chargepred import baseline, config, data, samples as samples_mod, taper, tft
from chargepred.folds import StratifiedByVehicleGroupKFold
from chargepred.normalizer import Normalizer

OUT = 'results_folds'
METHODS = {
    'taper_rf': ('taper', 'rf'), 'taper_true': ('taper', 'true'),
    'baseline_rf': ('baseline', 'rf'), 'baseline_lgbm': ('baseline', 'lgbm'),
    'baseline_linear': ('baseline', 'linear'), 'tft': ('tft', 'tft'),
}

_CURVES: dict[str, pd.DataFrame] = {}
_CAPTURE = False


def _integrate_capture(m, ts, m0, m1, norm):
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
    if _CAPTURE:
        _CURVES[m.seg_uid] = pd.DataFrame({
            'soc': socs, 'P_pred_kW': cr.copy() * m.tier_kw,
            'tier_kw': m.tier_kw, 'taper_onset_pred': int(ts)})
    cr = np.maximum(cr * m.y_to_crate, config.EPS)
    band = socs < int(m.target_soc)
    return float(np.sum(config.SOC_FRAC / cr[band]) * 60.0)


taper._integrate = _integrate_capture


def _load():
    e_cap = data.load_ecap()
    df = data.load_segments()
    ambient = data.load_ambient()
    tier = data.load_tier()
    smp, meta = samples_mod.build_samples(df, ambient, Normalizer(e_cap), tier)
    smp, meta = taper.attach_taper(smp, meta, df)
    return smp, meta, e_cap


def _run(key, smp, meta, e_cap, splitter, capture=False):
    global _CAPTURE
    kind, method = METHODS[key]
    if kind == 'taper':
        _CAPTURE = capture
        fm, sp = taper.run_cv(smp, meta, e_cap, method=method, splitter=splitter)
        _CAPTURE = False
    elif kind == 'tft':
        fm, sp = tft.run_cv(smp, meta, e_cap, splitter=splitter)
    else:
        fm, sp = baseline.run_cv(smp, meta, method=method, splitter=splitter)
    return fm, sp


def _curve_long(smp, curves, seg_fold):
    rows = []
    for sid, cdf in curves.items():
        true_y = (smp[smp.seg_uid == sid][['soc', 'y']]
                  .rename(columns={'y': 'y_true'}))
        tier_kw = float(cdf['tier_kw'].iloc[0])
        m = cdf.merge(true_y, on='soc', how='left')
        m['P_true_kW'] = m['y_true'] * tier_kw
        m.insert(0, 'fold', int(seg_fold.get(sid, -1)))
        m.insert(1, 'seg_uid', sid)
        rows.append(m[['fold', 'seg_uid', 'soc', 'P_true_kW',
                       'P_pred_kW', 'taper_onset_pred']])
    return pd.concat(rows, ignore_index=True)


def _plot_fold_curves(long, k, n_show=12):
    sids = sorted(long[long.fold == k]['seg_uid'].unique())
    if not sids:
        return
    pick = sids if len(sids) <= n_show else [sids[int(i)] for i in
                                             np.linspace(0, len(sids) - 1, n_show)]
    ncol, nrow = 4, int(np.ceil(len(pick) / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow), squeeze=False)
    for ax, sid in zip(axes.ravel(), pick):
        g = long[(long.fold == k) & (long.seg_uid == sid)]
        ax.plot(g['soc'], g['P_true_kW'], 'o-', ms=2.5, lw=1, label='Measured', color='#1f77b4')
        ax.plot(g['soc'], g['P_pred_kW'], '-', lw=1.8, label='Predicted', color='#d62728')
        ax.axvline(int(g['taper_onset_pred'].iloc[0]), ls='--', c='gray', lw=0.8)
        ax.set_title(sid, fontsize=9); ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(pick):]:
        ax.axis('off')
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel('SOC (%)'); fig.supylabel('Power (kW)')
    fig.suptitle(f'Fold {k} validation segments, taper_rf: predicted vs measured power (dashed: predicted taper onset)',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'fold{k}_power_profiles.png'), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    smp, meta, e_cap = _load()
    strat = StratifiedByVehicleGroupKFold(config.N_SPLITS)

    groups = smp['seg_uid'].to_numpy()
    bal_rows, seg_fold = [], {}
    for k, (_, va) in enumerate(strat.split(smp, groups=groups), 1):
        sub = smp.iloc[va]
        for sid in sub['seg_uid'].unique():
            seg_fold[sid] = k
        for v, g in sub.groupby('veh'):
            bal_rows.append({'fold': k, 'vehicle': v, 'n_val_segments': g['seg_uid'].nunique()})
    pd.DataFrame(bal_rows).pivot(index='fold', columns='vehicle',
        values='n_val_segments').to_csv(os.path.join(OUT, 'segments_per_fold_vehicle.csv'),
                                    encoding='utf-8-sig')

    metric_rows = []
    for key in METHODS:
        _CURVES.clear()
        fm, sp = _run(key, smp, meta, e_cap, strat, capture=(key == 'taper_rf'))
        for r in fm.itertuples(index=False):
            metric_rows.append({'fold': r.fold, 'method': key, 'RMSE_min': round(r.RMSE_min, 3),
                                'MAPE': round(r.MAPE, 4), 'n_eval_segments': r.n_eval_segments})
        print(f"[{key}] RMSE per fold: "
              + " ".join(f"{x:.2f}" for x in fm['RMSE_min']))
        if key == 'taper_rf':
            sp[['seg_uid', 'veh', 'fold', 'init_soc', 'target_soc', 'taper_onset_pred',
                'duration_pred_min', 'duration_true_min']].to_csv(
                os.path.join(OUT, 'taper_rf_duration_by_fold.csv'),
                index=False, encoding='utf-8-sig')
            long = _curve_long(smp, dict(_CURVES), seg_fold)
            long.to_csv(os.path.join(OUT, 'taper_rf_profiles_by_fold.csv'),
                        index=False, encoding='utf-8-sig')
            for k in range(1, config.N_SPLITS + 1):
                _plot_fold_curves(long, k)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(os.path.join(OUT, 'fold_metrics_by_method.csv'), index=False,
                   encoding='utf-8-sig')
    print('\n=== RMSE (min) per fold and method ===')
    print(metrics.pivot(index='fold', columns='method', values='RMSE_min').to_string())
    print('\n=== MAPE (%) per fold and method ===')
    pm = metrics.pivot(index='fold', columns='method', values='MAPE') * 100
    print(pm.round(2).to_string())
    print(f"\nAll outputs written to {OUT}/")
    return metrics


if __name__ == '__main__':
    main()
