"""Ablation of the two-stage structure and the SOH feature (Section IV-C, Table VIII).

Arms differ only in whether the training set is split at the taper onset and how the
split is predicted (same features, LightGBM settings, inner split and integration):
  single       one power model over the whole SOC range
  w/o SOH      two-stage model, taper onset from the initial conditions only
  proposed     two-stage model, taper onset from initial conditions + yearly SOH
  oracle       two-stage model with the detected taper onset
Folds: vehicle-stratified five-fold CV on the 577 evaluation segments. Metrics are
per-vehicle per-fold averages. Wilcoxon signed-rank tests compare |e| between arms.
--with-aging adds the alternative aging features (days, soh_roll).

    python run_ablation_cv.py [--with-aging]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from chargepred import aging as ag, config, data, samples as sm, taper
from chargepred.folds import StratifiedByVehicleGroupKFold
from chargepred.normalizer import Normalizer

ARMS = {'A_single_stage': ('single', None), 'C0_two_stage_no_SOH': ('rf', None),
        'C_proposed': ('rf', 'soh_year'), 'D_oracle_onset': ('true', None)}
AGING_ARMS = {'C+days': ('rf', 'days'), 'C+soh_roll': ('rf', 'soh_roll')}
VID = {'16': 'V1', '19': 'V2', '2': 'V3', '9': 'V4'}
OUT = Path('results_ablation')

_CURVES: dict = {}
_orig_integrate = taper._integrate


def _capture(arm):
    def wrapped(m, ts, m0, m1, norm):
        socs = np.arange(int(m.init_soc), int(m.target_soc))
        feat = pd.DataFrame({'init_soc': m.init_soc, 'init_max_temp': m.init_max_temp,
                             'ambient_temp': m.ambient_temp, 'tier_crate': m.tier_crate,
                             'soc': socs})
        Xf = norm.transform_feat(feat[config.FEATURES])
        y = np.empty(len(socs))
        st = socs >= ts
        if (~st).any():
            y[~st] = m0.predict(Xf[~st])
        if st.any():
            y[st] = m1.predict(Xf[st])
        _CURVES[(arm, m.seg_uid)] = (socs, y)
        return _orig_integrate(m, ts, m0, m1, norm)
    return wrapped


def load(anchor: str):
    e_cap = data.load_ecap(); df = data.load_segments()
    smp, meta = sm.build_samples(df, data.load_ambient(), Normalizer(e_cap), data.load_tier())
    if anchor != 'plateau':
        import phase_point_detection as ppd
        _orig = ppd.detect_session
        ppd.detect_session = lambda g, *a, **k: _orig(
            g, *a, params=ppd.PhaseParams(taper_anchor=anchor), **k)
    smp, meta = taper.attach_taper(smp, meta, df)
    meta = ag.add_static(meta, e_cap)
    return e_cap, smp, meta


def per_fold(sp):
    err = sp['duration_pred_min'] - sp['duration_true_min']
    sp = sp.assign(_se=err ** 2, _ape=err.abs() / sp['duration_true_min'])
    return (sp.groupby(['arm', 'veh', 'fold'])
              .agg(RMSE=('_se', lambda s: float(np.sqrt(s.mean()))),
                   MAPE=('_ape', 'mean'), n=('_se', 'size')).reset_index())


def pooled(sp, by):
    e = sp['duration_pred_min'] - sp['duration_true_min']
    sp = sp.assign(_se=e ** 2, _ae=e.abs(), _ape=e.abs() / sp['duration_true_min'])
    return (sp.groupby(by).agg(n=('_se', 'size'),
                               RMSE=('_se', lambda s: float(np.sqrt(s.mean()))),
                               MAE=('_ae', 'mean'), MAPE=('_ape', 'mean'))
              .reset_index())


def region_power_error(smp, meta_eval):
    truth = smp.set_index(['seg_uid', 'soc'])[config.TARGET]
    tap = meta_eval.set_index('seg_uid')['taper_soc_true']
    rows = []
    for (arm, sid), (socs, y) in _CURVES.items():
        t = tap.get(sid, np.nan)
        for s, yp in zip(socs, y):
            yt = truth.get((sid, int(s)))
            if yt is None:
                continue
            region = ('no_taper' if t != t else ('pre_taper' if s < t else 'post_taper'))
            rows.append((arm, sid, sid.split('_')[0], region, abs(yp - yt)))
    R = pd.DataFrame(rows, columns=['arm', 'seg_uid', 'veh', 'region', 'abs_err_y'])
    g1 = R.groupby(['arm', 'region']).abs_err_y.agg(['size', 'mean']).reset_index()
    g1.insert(1, 'veh', 'fleet')
    g2 = R.groupby(['arm', 'veh', 'region']).abs_err_y.agg(['size', 'mean']).reset_index()
    out = pd.concat([g1, g2], ignore_index=True).rename(columns={'size': 'n_soc_points', 'mean': 'y_MAE'})
    out['vehicle'] = out['veh'].map(VID).fillna(out['veh'])
    return out


def wilcoxon_tests(sp, a='A_single_stage', c='C_proposed'):
    w = sp.pivot_table(index=['seg_uid', 'veh'], columns='arm', values='abs_e').reset_index()
    rows = []
    for name, g in [('fleet', w), *[(VID[v], g) for v, g in w.groupby('veh')]]:
        d = g[a] - g[c]
        stat, p = wilcoxon(g[a], g[c])
        rows.append({'scope': name, 'n': len(g), f'mean_abs_e_{a}': g[a].mean(),
                     f'mean_abs_e_{c}': g[c].mean(), 'median_diff_A_minus_C': d.median(),
                     'share_C_better': (d > 0).mean(), 'Wilcoxon_W': stat, 'p_value': p})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anchor', default='plateau', choices=['plateau', 'drop_start'])
    ap.add_argument('--with-aging', action='store_true')
    args = ap.parse_args()
    out = OUT if args.anchor == 'plateau' else OUT / args.anchor
    arms = dict(ARMS)
    if args.with_aging:
        out = out / 'aging_variants'
        arms.update(AGING_ARMS)
    out.mkdir(parents=True, exist_ok=True)

    e_cap, smp, meta = load(args.anchor)
    strat = StratifiedByVehicleGroupKFold(config.N_SPLITS)
    sps = []
    for arm, (method, aging) in arms.items():
        taper._integrate = _capture(arm)
        try:
            _, sp = taper.run_cv(smp, meta, e_cap, method=method, splitter=strat,
                                    aging=aging)
        finally:
            taper._integrate = _orig_integrate
        sps.append(sp.assign(arm=arm))
        print(f'{arm} done ({len(sp)} segments)')
    sp = pd.concat(sps, ignore_index=True)
    sp['e'] = sp['duration_true_min'] - sp['duration_pred_min']  # e = t_chg - t_hat_chg, as in the paper
    sp['abs_e'] = sp['e'].abs()
    sp['vehicle'] = sp['veh'].map(VID)
    tt = sp['taper_soc_true']
    sp['segment_type'] = np.where(tt.isna(), 'no_taper_detected',
                          np.where(sp['target_soc'] > tt, 'crosses_taper', 'ends_before_taper'))
    sp[['arm', 'fold', 'seg_uid', 'vehicle', 'init_soc', 'target_soc', 'taper_soc_true',
        'taper_onset_pred', 'duration_true_min', 'duration_pred_min', 'e', 'segment_type']].to_csv(
        out / 'ablation_segment_predictions.csv', index=False, encoding='utf-8-sig')

    pf = per_fold(sp)
    pf.assign(vehicle=pf.veh.map(VID)).to_csv(out / 'ablation_per_fold.csv', index=False, encoding='utf-8-sig')
    t3 = (pf.groupby(['arm', 'veh']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_std=('RMSE', 'std'),
                                       MAPE_mean=('MAPE', 'mean'), MAPE_std=('MAPE', 'std'),
                                       n_segments=('n', 'sum')).reset_index())
    t3['vehicle'] = t3.veh.map(VID)
    fleet = t3.groupby('arm')[['RMSE_mean', 'MAPE_mean']].mean().reset_index().assign(vehicle='mean_4veh')
    t3 = pd.concat([t3.drop(columns='veh'), fleet], ignore_index=True)
    t3.to_csv(out / 'ablation_per_vehicle_fold_mean.csv', index=False, encoding='utf-8-sig')

    pl = pd.concat([pooled(sp, ['arm']).assign(vehicle='fleet'),
                    pooled(sp, ['arm', 'vehicle'])], ignore_index=True)
    pl.to_csv(out / 'ablation_pooled.csv', index=False, encoding='utf-8-sig')

    ty = pooled(sp, ['arm', 'segment_type'])
    ty.to_csv(out / 'ablation_by_segment_type.csv', index=False, encoding='utf-8-sig')

    meta_eval = meta[~meta['is_phantom']]
    rp = region_power_error(smp, meta_eval)
    rp.to_csv(out / 'ablation_power_error_by_region.csv', index=False, encoding='utf-8-sig')

    pairs = [('A_single_stage', 'C_proposed'), ('C_proposed', 'D_oracle_onset'),
             ('A_single_stage', 'C0_two_stage_no_SOH'), ('C0_two_stage_no_SOH', 'C_proposed')]
    pairs += [(a, c) for c in AGING_ARMS if c in arms for a in ('A_single_stage', 'C_proposed')]
    wt = pd.concat([wilcoxon_tests(sp, a, c).assign(comparison=f'{a} vs {c}') for a, c in pairs],
                   ignore_index=True)
    wt.to_csv(out / 'ablation_wilcoxon.csv', index=False, encoding='utf-8-sig')
    fd = (pooled(sp, ['arm', 'fold']).pivot(index='fold', columns='arm', values=['RMSE', 'MAPE']))
    fd[('ΔRMSE', 'C-A')] = fd[('RMSE', 'C_proposed')] - fd[('RMSE', 'A_single_stage')]
    fd[('ΔMAPE', 'C-A')] = fd[('MAPE', 'C_proposed')] - fd[('MAPE', 'A_single_stage')]
    fd.to_csv(out / 'ablation_fold_differences.csv', encoding='utf-8-sig')

    tp = sp[sp['taper_soc_true'].notna() & (sp['arm'] != 'A_single_stage')].copy()
    tp['taper_onset_AE'] = (tp['taper_onset_pred'] - tp['taper_soc_true']).abs()
    tp['V2_gap'] = (tp['vehicle'] == 'V2') & tp['taper_onset_pred'].between(70, 75)
    sm_ = pd.concat([tp.groupby('arm').agg(taper_onset_MAE=('taper_onset_AE', 'mean'), n_V2_gap=('V2_gap', 'sum'))
                       .assign(vehicle='fleet').reset_index(),
                     tp.groupby(['arm', 'vehicle']).agg(taper_onset_MAE=('taper_onset_AE', 'mean')).reset_index()],
                    ignore_index=True)
    sm_.to_csv(out / 'ablation_taper_onset_MAE.csv', index=False, encoding='utf-8-sig')

    pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)
    print('\n=== Per-vehicle per-fold average over five folds ===')
    print(t3.pivot(index='vehicle', columns='arm', values=['RMSE_mean', 'MAPE_mean']).round(4))
    print('\n=== Pooled ===\n', pl.round(4).to_string(index=False))
    print('\n=== By segment type ===\n', ty.round(4).to_string(index=False))
    print('\n=== Power error by region (MAE of charger utilization y) ===')
    print(rp[rp.veh == 'fleet'].pivot(index='region', columns='arm', values='y_MAE').round(4))
    print(rp[rp.veh != 'fleet'].pivot_table(index=['vehicle', 'region'], columns='arm',
                                           values='y_MAE').round(4))
    print('\n=== Wilcoxon ===\n', wt.round(4).to_string(index=False))
    print('\n=== Per fold (pooled) ===\n', fd.round(4))
    print('\n=== Taper-onset MAE ===')
    print(sm_.pivot(index='arm', columns='vehicle', values='taper_onset_MAE').round(2))
    print(sm_[sm_.vehicle == 'fleet'][['arm', 'n_V2_gap']].to_string(index=False))
    print(f'\nWritten to {out}/')


if __name__ == '__main__':
    main()
