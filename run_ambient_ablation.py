"""Ambient-temperature analysis (Section V-B, Fig. 2, Table IX).

1) Pearson correlation between the initial battery temperature and the ambient
   temperature for each vehicle.
2) Ablation: the models are retrained without T_out (removed from the power-model,
   taper-onset and benchmark features) on the same vehicle-stratified folds.

    python run_ambient_ablation.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

from chargepred import baseline, config, data, samples as sm, taper
from chargepred.folds import StratifiedByVehicleGroupKFold
from chargepred.normalizer import Normalizer

OUT = Path(__file__).resolve().parent / 'results_ambient'
VID = {'16': 'V1', '19': 'V2', '2': 'V3', '9': 'V4'}
DROP = 'ambient_temp'


def correlations(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, m in [('all_608', meta), ('eval_577', meta[~meta['is_phantom']])]:
        for v, g in [('fleet', m), *[(VID[k], x) for k, x in m.groupby('veh')]]:
            r, pr = pearsonr(g['init_max_temp'], g['ambient_temp'])
            rho, ps = spearmanr(g['init_max_temp'], g['ambient_temp'])
            slope = np.polyfit(g['ambient_temp'], g['init_max_temp'], 1)[0]
            rows.append({'scope': scope, 'vehicle': v, 'n': len(g), 'Pearson_r': r, 'R2': r * r,
                         'Pearson_p': pr, 'Spearman_rho': rho, 'Spearman_p': ps,
                         'slope_degC_per_degC': slope,
                         'batt_temp_std': g['init_max_temp'].std(),
                         'ambient_temp_std': g['ambient_temp'].std()})
    return pd.DataFrame(rows)


def run_arm(kind, method, smp, meta, e_cap, strat):
    if kind == 'taper':
        _, sp = taper.run_cv(smp, meta, e_cap, method=method, splitter=strat)
    else:
        _, sp = baseline.run_cv(smp, meta, method=method, splitter=strat)
    return sp[['seg_uid', 'veh', 'fold', 'duration_pred_min', 'duration_true_min']]


def main():
    OUT.mkdir(exist_ok=True)
    e_cap = data.load_ecap(); df = data.load_segments()
    smp, meta = sm.build_samples(df, data.load_ambient(), Normalizer(e_cap), data.load_tier())
    smp, meta = taper.attach_taper(smp, meta, df)

    corr = correlations(meta)
    corr.to_csv(OUT / 'temperature_correlation.csv', index=False, encoding='utf-8-sig')

    full = {k: list(getattr(config, k)) for k in
            ('FEATURES', 'TAPER_INIT_FEATURES', 'BASELINE_FEATURES')}
    strat = StratifiedByVehicleGroupKFold(config.N_SPLITS)
    arms = [('taper', 'rf'), ('taper', 'true'), ('baseline', 'rf')]
    sps = []
    for variant in ('with_ambient', 'without_ambient'):
        for k, cols in full.items():
            setattr(config, k, [c for c in cols if not (variant == 'without_ambient' and c == DROP)])
        for kind, method in arms:
            sp = run_arm(kind, method, smp, meta, e_cap, strat)
            sps.append(sp.assign(model=f'{kind}_{method}', features=variant))
            print(f'{kind}_{method} {variant} done')
    for k, cols in full.items():
        setattr(config, k, cols)

    sp = pd.concat(sps, ignore_index=True)
    sp['vehicle'] = sp['veh'].map(VID)
    sp['e'] = sp['duration_true_min'] - sp['duration_pred_min']
    sp['abs_e'] = sp['e'].abs()
    sp['ape'] = sp['abs_e'] / sp['duration_true_min']
    sp.to_csv(OUT / 'segment_predictions.csv', index=False, encoding='utf-8-sig')

    pf = (sp.groupby(['model', 'features', 'vehicle', 'fold'])
            .agg(RMSE=('e', lambda s: float(np.sqrt((s ** 2).mean()))), MAPE=('ape', 'mean'))
            .reset_index())
    t3 = pf.groupby(['model', 'features', 'vehicle'])[['RMSE', 'MAPE']].mean().reset_index()
    t3 = pd.concat([t3, t3.groupby(['model', 'features'])[['RMSE', 'MAPE']].mean().reset_index()
                    .assign(vehicle='mean_4veh')], ignore_index=True)
    t3.to_csv(OUT / 'per_vehicle_fold_mean.csv', index=False, encoding='utf-8-sig')
    pl = pd.concat([sp.groupby(['model', 'features']).apply(
                        lambda g: pd.Series({'RMSE': np.sqrt((g.e ** 2).mean()), 'MAPE': g.ape.mean()}),
                        include_groups=False).reset_index().assign(vehicle='fleet'),
                    sp.groupby(['model', 'features', 'vehicle']).apply(
                        lambda g: pd.Series({'RMSE': np.sqrt((g.e ** 2).mean()), 'MAPE': g.ape.mean()}),
                        include_groups=False).reset_index()], ignore_index=True)
    pl.to_csv(OUT / 'pooled.csv', index=False, encoding='utf-8-sig')

    wt = []
    for mdl, g in sp.groupby('model'):
        w = g.pivot_table(index=['seg_uid', 'vehicle'], columns='features', values='abs_e').reset_index()
        for v, x in [('fleet', w), *list(w.groupby('vehicle'))]:
            d = x['without_ambient'] - x['with_ambient']
            stat, p = wilcoxon(x['with_ambient'], x['without_ambient'])
            wt.append({'model': mdl, 'vehicle': v, 'n': len(x),
                       'mean_abs_e_with': x['with_ambient'].mean(), 'mean_abs_e_without': x['without_ambient'].mean(),
                       'median_abs_e_increase': d.median(), 'share_with_better': (d > 0).mean(), 'p_value': p})
    wt = pd.DataFrame(wt)
    wt.to_csv(OUT / 'Wilcoxon.csv', index=False, encoding='utf-8-sig')

    pd.set_option('display.width', 220)
    print('\n=== Correlation ===\n', corr.round(3).to_string(index=False))
    print('\n=== RMSE, per-vehicle per-fold average over five folds ===')
    print(t3.pivot_table(index=['model', 'features'], columns='vehicle', values='RMSE').round(2))
    print('\n=== MAPE(%) ===')
    print((t3.pivot_table(index=['model', 'features'], columns='vehicle', values='MAPE') * 100).round(2))
    print('\n=== Pooled ===\n', pl[pl.vehicle == 'fleet'].round(4).to_string(index=False))
    print('\n=== Wilcoxon (with vs without ambient temperature) ===\n', wt.round(4).to_string(index=False))
    print(f'\nWritten to {OUT}/')


if __name__ == '__main__':
    main()
