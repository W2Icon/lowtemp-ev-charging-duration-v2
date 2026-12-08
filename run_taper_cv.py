"""Taper-aware two-stage model with five-fold CV.

    python run_taper_cv.py                   # proposed model (rf)
    python run_taper_cv.py --method true     # oracle taper onset
    python run_taper_cv.py --method single   # single-stage model
    python run_taper_cv.py --method all
"""
from __future__ import annotations

import argparse

import pandas as pd

from chargepred import baseline, config, data, samples, taper
from chargepred.normalizer import Normalizer


def _load():
    e_cap = data.load_ecap()
    df = data.load_segments()
    ambient = data.load_ambient()
    tier = data.load_tier()
    smp, meta = samples.build_samples(df, ambient, Normalizer(e_cap), tier)
    smp, meta = taper.attach_taper(smp, meta, df)
    n_tap = int(meta['taper_soc_true'].notna().sum())
    print(f'{len(meta)} segments ({n_tap} with taper), {len(smp)} samples, '
          f'{int(meta.is_phantom.sum())} SOC-artifact segments')
    return smp, meta, e_cap


def _run_one(smp, meta, e_cap, method, model_name):
    fm, sp = taper.run_cv(smp, meta, e_cap, method=method, model_name=model_name)
    fm.to_csv(f'taper_cv_metrics_{method}.csv', index=False, encoding='utf-8-sig')
    sp.to_csv(f'taper_cv_predictions_{method}.csv', index=False, encoding='utf-8-sig')
    rep = taper.report(fm)
    print(f"[{method}] RMSE {rep.loc[0, 'mean']:.2f}±{rep.loc[0, 'std']:.2f} min | "
          f"MAPE {rep.loc[1, 'mean']:.2%} | taper-onset MAE {rep.loc[2, 'mean']:.2f}")
    byveh = baseline.report_by_vehicle(sp)
    byveh.to_csv(f'taper_cv_byvehicle_{method}.csv', index=False,
                 encoding='utf-8-sig')
    print('  Per vehicle:')
    for r in byveh.itertuples(index=False):
        print(f"    Vehicle {r.vehicle}: RMSE {r.RMSE_min:.2f} min | MAPE {r.MAPE:.2%} "
              f"({r.n_eval_segments} segments)")
    return fm


def main(method: str = None, model_name: str = None):
    smp, meta, e_cap = _load()
    method = method or config.TAPER_METHOD
    if method == 'all':
        rows = []
        for m in config.TAPER_METHODS:
            fm = _run_one(smp, meta, e_cap, m, model_name)
            rows.append({'method': m, 'RMSE_mean': fm['RMSE_min'].mean(),
                         'RMSE_std': fm['RMSE_min'].std(),
                         'MAPE_mean': fm['MAPE'].mean(),
                         'taper_onset_MAE_mean': fm['taper_onset_MAE'].mean()})
        summary = pd.DataFrame(rows)
        summary.to_csv('taper_cv_summary.csv', index=False, encoding='utf-8-sig')
        print('\nMethod comparison:')
        print(summary.to_string(index=False))
        return summary
    return _run_one(smp, meta, e_cap, method, model_name)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Five-fold CV of the taper-aware two-stage duration model')
    ap.add_argument('--method', default=None,
                    choices=['all', *config.TAPER_METHODS],
                    help=f'taper-onset method (default {config.TAPER_METHOD}, the proposed model)')
    ap.add_argument('--model', default=None, choices=['lgbm', 'xgb', 'hist'],
                    help=f'power regressor (default {config.MODEL_NAME})')
    a = ap.parse_args()
    main(a.method, a.model)
