"""Main comparison under vehicle-stratified five-fold CV (Section IV-A).

One model is trained jointly on the four vehicles, and every validation fold holds about
20% of the segments of each vehicle.

    python run_balanced_cv.py [--methods taper_rf,baseline_rf]
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.model_selection import GroupKFold

from chargepred import baseline, config, data, samples as samples_mod, taper, tft
from chargepred.folds import StratifiedByVehicleGroupKFold
from chargepred.normalizer import Normalizer

METHODS = {
    'taper_rf': ('taper', 'rf'), 'taper_true': ('taper', 'true'),
    'baseline_rf': ('baseline', 'rf'), 'baseline_lgbm': ('baseline', 'lgbm'),
    'baseline_linear': ('baseline', 'linear'),
    'tft': ('tft', 'tft'),
}


def _load():
    e_cap = data.load_ecap()
    df = data.load_segments()
    ambient = data.load_ambient()
    tier = data.load_tier()
    smp, meta = samples_mod.build_samples(df, ambient, Normalizer(e_cap), tier)
    smp, meta = taper.attach_taper(smp, meta, df)
    return smp, meta, e_cap


def _run(key, smp, meta, e_cap, splitter):
    kind, method = METHODS[key]
    mae = float('nan')
    if kind == 'taper':
        fm, sp = taper.run_cv(smp, meta, e_cap, method=method, splitter=splitter)
        mae = taper.report(fm).loc[2, 'mean']
    elif kind == 'tft':
        fm, sp = tft.run_cv(smp, meta, e_cap, splitter=splitter)
    else:
        fm, sp = baseline.run_cv(smp, meta, method=method, splitter=splitter)
    return ({'RMSE_mean': fm['RMSE_min'].mean(), 'RMSE_std': fm['RMSE_min'].std(),
             'MAPE_mean': fm['MAPE'].mean(), 'taper_onset_MAE_mean': mae}, sp, fm)


def main(methods=None):
    smp, meta, e_cap = _load()
    methods = methods or list(METHODS)
    strat = StratifiedByVehicleGroupKFold(config.N_SPLITS)
    default = GroupKFold(n_splits=config.N_SPLITS)

    groups = smp['seg_uid'].to_numpy()
    rows = []
    for tag, sp_ in [('stratified_by_vehicle', strat), ('GroupKFold', default)]:
        for k, (_, va) in enumerate(sp_.split(smp, groups=groups), 1):
            sub = smp.iloc[va]
            for v, g in sub.groupby('veh'):
                rows.append({'cv_split': tag, 'fold': k, 'vehicle': v,
                             'n_val_segments': g['seg_uid'].nunique()})
    fb = pd.DataFrame(rows)
    fb.to_csv('balanced_cv_fold_balance.csv', index=False, encoding='utf-8-sig')
    tot = smp.groupby('veh')['seg_uid'].nunique()
    print('Segments per vehicle:', dict(tot))
    for tag in ('stratified_by_vehicle', 'GroupKFold'):
        piv = (fb[fb.cv_split == tag].pivot(index='vehicle', columns='fold',
               values='n_val_segments').fillna(0).astype(int))
        ratio = piv.div(tot, axis=0)
        print(f'\n[{tag}] validation segments per fold and vehicle:')
        print(piv.to_string())
        print(f'  validation share per fold (target 0.20, closer means more balanced)  '
              f'min={ratio.values.min():.2f}  max={ratio.values.max():.2f}')

    summ, byveh_rows = [], []
    for key in methods:
        for tag, sp_ in [('stratified_by_vehicle', strat), ('GroupKFold', default)]:
            res, sp, fm = _run(key, smp, meta, e_cap, sp_)
            summ.append({'method': key, 'cv_split': tag, **res})
            if tag == 'stratified_by_vehicle':
                bv = baseline.report_by_vehicle(sp)
                for r in bv.itertuples(index=False):
                    byveh_rows.append({'method': key, 'vehicle': r.vehicle,
                                       'RMSE_min': r.RMSE_min, 'MAPE': r.MAPE,
                                       'n_eval_segments': r.n_eval_segments})
    summary = pd.DataFrame(summ)
    summary.to_csv('balanced_cv_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(byveh_rows).to_csv('balanced_cv_byvehicle.csv', index=False,
                                    encoding='utf-8-sig')

    print('\n========== Vehicle-stratified vs plain GroupKFold ==========')
    piv = summary.pivot(index='method', columns='cv_split', values='RMSE_mean')
    pivm = summary.pivot(index='method', columns='cv_split', values='MAPE_mean')
    print('\nRMSE (min):'); print(piv.round(2).to_string())
    print('\nMAPE:'); print((pivm * 100).round(2).astype(str).add('%').to_string())
    print('\nPer-vehicle results under the stratified split -> balanced_cv_byvehicle.csv')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Five-fold CV with vehicle-stratified, segment-grouped folds (all four vehicles pooled)')
    ap.add_argument('--methods', default=None,
                    help='comma-separated methods (default: all of %s)' % ','.join(METHODS))
    a = ap.parse_args()
    main(a.methods.split(',') if a.methods else None)
