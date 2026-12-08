"""Direct duration regression benchmarks (RF, MLR, LightGBM).

    python run_baseline_cv.py --method rf|linear|lgbm|all
"""
from __future__ import annotations

import argparse

import pandas as pd

from chargepred import baseline, config, data, samples
from chargepred.normalizer import Normalizer


def _load():
    e_cap = data.load_ecap()
    df = data.load_segments()
    ambient = data.load_ambient()
    tier = data.load_tier()
    smp, meta = samples.build_samples(df, ambient, Normalizer(e_cap), tier)
    print(f'{len(meta)} segments ({int((~meta.is_phantom).sum())} evaluated, '
          f'{int(meta.is_phantom.sum())} SOC artifacts), {len(smp)} samples')
    return smp, meta


def _run_one(smp, meta, method):
    fm, sp = baseline.run_cv(smp, meta, method=method)
    fm.to_csv(f'baseline_cv_metrics_{method}.csv', index=False, encoding='utf-8-sig')
    sp.to_csv(f'baseline_cv_predictions_{method}.csv', index=False,
              encoding='utf-8-sig')
    rep = baseline.report(fm)
    print(f"[{method}] RMSE {rep.loc[0, 'mean']:.2f}±{rep.loc[0, 'std']:.2f} min | "
          f"MAPE {rep.loc[1, 'mean']:.2%}")
    byveh = baseline.report_by_vehicle(sp)
    byveh.to_csv(f'baseline_cv_byvehicle_{method}.csv', index=False,
                 encoding='utf-8-sig')
    print('  Per vehicle:')
    for r in byveh.itertuples(index=False):
        print(f"    Vehicle {r.vehicle}: RMSE {r.RMSE_min:.2f} min | MAPE {r.MAPE:.2%} "
              f"({r.n_eval_segments} segments)")
    return fm


def main(method: str = None):
    smp, meta = _load()
    method = method or config.BASELINE_METHOD
    if method == 'all':
        rows = []
        for m in config.BASELINE_METHODS:
            fm = _run_one(smp, meta, m)
            rows.append({'method': m, 'RMSE_mean': fm['RMSE_min'].mean(),
                         'RMSE_std': fm['RMSE_min'].std(),
                         'MAPE_mean': fm['MAPE'].mean()})
        summary = pd.DataFrame(rows)
        summary.to_csv('baseline_cv_summary.csv', index=False, encoding='utf-8-sig')
        print('\nBenchmark comparison:')
        print(summary.to_string(index=False))
        return summary
    return _run_one(smp, meta, method)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Five-fold CV of the direct duration regression benchmarks')
    ap.add_argument('--method', default=None,
                    choices=['all', *config.BASELINE_METHODS],
                    help=f'regressor (default {config.BASELINE_METHOD})')
    a = ap.parse_args()
    main(a.method)
