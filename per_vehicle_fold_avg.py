"""Per-vehicle errors under vehicle-stratified five-fold CV (Table VII).

RMSE and MAPE are computed for each vehicle in each fold and then averaged over the
five folds. Outputs per-vehicle mean +/- std and the per-fold details.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chargepred import baseline, config, data, samples as sm, taper, tft
from chargepred.folds import StratifiedByVehicleGroupKFold
from chargepred.normalizer import Normalizer

METHODS = {
    'taper_rf': ('taper', 'rf'), 'taper_true': ('taper', 'true'),
    'baseline_rf': ('baseline', 'rf'), 'baseline_lgbm': ('baseline', 'lgbm'),
    'baseline_linear': ('baseline', 'linear'), 'tft': ('tft', 'tft'),
}


def _seg_pred(key, smp, meta, e_cap, splitter):
    kind, method = METHODS[key]
    if kind == 'taper':
        _, sp = taper.run_cv(smp, meta, e_cap, method=method, splitter=splitter)
    elif kind == 'tft':
        _, sp = tft.run_cv(smp, meta, e_cap, splitter=splitter)
    else:
        _, sp = baseline.run_cv(smp, meta, method=method, splitter=splitter)
    return sp[['veh', 'fold', 'duration_pred_min', 'duration_true_min']]


def main():
    e_cap = data.load_ecap(); df = data.load_segments()
    amb = data.load_ambient(); tier = data.load_tier()
    smp, meta = sm.build_samples(df, amb, Normalizer(e_cap), tier)
    smp, meta = taper.attach_taper(smp, meta, df)
    strat = StratifiedByVehicleGroupKFold(config.N_SPLITS)

    detail, summ = [], []
    for key in METHODS:
        sp = _seg_pred(key, smp, meta, e_cap, strat)
        err = sp['duration_pred_min'] - sp['duration_true_min']
        sp = sp.assign(_se=err ** 2, _ape=err.abs() / sp['duration_true_min'])
        pf = (sp.groupby(['veh', 'fold'])
                .agg(RMSE_min=('_se', lambda s: float(np.sqrt(s.mean()))),
                     MAPE=('_ape', 'mean'), n_segments=('_se', 'size'))
                .reset_index())
        pf.insert(0, 'method', key)
        detail.append(pf)
        for v, g in pf.groupby('veh'):
            summ.append({'vehicle': v, 'method': key,
                         'RMSE_mean_5fold': round(g['RMSE_min'].mean(), 3),
                         'RMSE_std_5fold': round(g['RMSE_min'].std(), 3),
                         'MAPE_mean_5fold': round(g['MAPE'].mean(), 4),
                         'MAPE_std_5fold': round(g['MAPE'].std(), 4),
                         'n_eval_segments': int(g['n_segments'].sum())})

    order = list(METHODS)
    detail = pd.concat(detail, ignore_index=True).rename(columns={'veh': 'vehicle'})
    detail['method'] = pd.Categorical(detail['method'], order, ordered=True)
    detail.sort_values(['vehicle', 'method', 'fold']).to_csv(
        'per_vehicle_per_fold_errors.csv', index=False, encoding='utf-8-sig')

    out = pd.DataFrame(summ)
    out['method'] = pd.Categorical(out['method'], order, ordered=True)
    out['vehicle'] = out['vehicle'].astype(str)
    out = out.sort_values(['vehicle', 'method'])
    out.to_csv('per_vehicle_fold_mean_errors.csv', index=False, encoding='utf-8-sig')

    print('=== Per-vehicle five-fold average (mean±std) ===')
    for v, g in out.groupby('vehicle'):
        print(f'Vehicle {v}:')
        for r in g.itertuples(index=False):
            print(f'  {r.method:<16} RMSE {r.RMSE_mean_5fold:5.2f}±{r.RMSE_std_5fold:.2f} | '
                  f'MAPE {r.MAPE_mean_5fold*100:5.2f}%±{r.MAPE_std_5fold*100:.2f}% '
                  f'({r.n_eval_segments} segments)')
    print('\nWritten per_vehicle_fold_mean_errors.csv and per_vehicle_per_fold_errors.csv')


if __name__ == '__main__':
    main()
