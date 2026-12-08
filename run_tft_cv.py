"""TFT profile benchmark with five-fold CV (requires torch).

    python run_tft_cv.py [--n-known 1]
"""
from __future__ import annotations

import argparse

from chargepred import config, data, samples, tft
from chargepred.normalizer import Normalizer


def _load():
    e_cap = data.load_ecap()
    df = data.load_segments()
    ambient = data.load_ambient()
    tier = data.load_tier()
    smp, meta = samples.build_samples(df, ambient, Normalizer(e_cap), tier)
    print(f'{len(meta)} segments ({int((~meta.is_phantom).sum())} evaluated, '
          f'{int(meta.is_phantom.sum())} SOC artifacts), {len(smp)} samples')
    return smp, meta, e_cap


def main(n_known: int = None):
    smp, meta, e_cap = _load()
    fm, sp = tft.run_cv(smp, meta, e_cap, n_known=n_known)
    fm.to_csv('tft_cv_metrics.csv', index=False, encoding='utf-8-sig')
    sp.to_csv('tft_cv_predictions.csv', index=False, encoding='utf-8-sig')
    rep = tft.report(fm)
    print(f"[tft] RMSE {rep.loc[0, 'mean']:.2f}±{rep.loc[0, 'std']:.2f} min | "
          f"MAPE {rep.loc[1, 'mean']:.2%}")
    byveh = tft.report_by_vehicle(sp)
    byveh.to_csv('tft_cv_byvehicle.csv', index=False, encoding='utf-8-sig')
    print('  Per vehicle:')
    for r in byveh.itertuples(index=False):
        print(f"    Vehicle {r.vehicle}: RMSE {r.RMSE_min:.2f} min | MAPE {r.MAPE:.2%} "
              f"({r.n_eval_segments} segments)")
    return fm


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Five-fold CV of the TFT profile benchmark')
    ap.add_argument('--n-known', type=int, default=None,
                    help=f'number of observed power points at inference (default {config.TFT_N_KNOWN})')
    a = ap.parse_args()
    main(a.n_known)
