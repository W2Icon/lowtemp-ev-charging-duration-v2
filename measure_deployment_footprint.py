"""Storage footprint of the deployed model (Section V-C, Table X(a)).

One model is trained jointly on all four vehicles and shared across the fleet: the
pre-taper and post-taper LightGBM power models and the 300-tree RF taper-onset regressor
with the yearly SOH feature. Each sub-model is saved with joblib (no compression) and
its size, number of trees and number of leaves are reported.
benchmark_deployment_runtime.py trains the same model with fit_fleet_model().

Output: deployment_footprint.csv.
    python measure_deployment_footprint.py
"""
from __future__ import annotations

import os
import tempfile

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

from chargepred import config, data, samples, taper
from chargepred.aging import prepare, split_features
from chargepred.normalizer import Normalizer
from chargepred.taper import _fit_power

MIB = 1024 * 1024


def fit_fleet_model():
    """Train the fleet-shared model on all segments. Returns (m0, m1, rf, norm, meta)."""
    e_cap = data.load_ecap()
    df = data.load_segments()
    smp, meta = samples.build_samples(df, data.load_ambient(),
                                      Normalizer(e_cap), data.load_tier())
    smp, meta = taper.attach_taper(smp, meta, df)

    norm = Normalizer(e_cap)
    norm.fit(smp[config.FEATURES].to_numpy())
    # inner 80:20 segment-grouped split for early stopping, as in the cross-validation
    gss = GroupShuffleSplit(n_splits=1, test_size=config.INNER_VAL_RATIO,
                            random_state=config.SEED)
    in_tr, in_va = next(gss.split(smp, groups=smp['seg_uid']))
    tr, iv = smp.iloc[in_tr], smp.iloc[in_va]
    rt, ri = taper._regime(tr), taper._regime(iv)
    m0 = _fit_power(tr[rt == 0], iv[ri == 0], config.FEATURES, norm, config.MODEL_NAME)
    m1 = _fit_power(tr[rt == 1], iv[ri == 1], config.FEATURES, norm, config.MODEL_NAME)

    meta = prepare(meta, config.TAPER_AGING, e_cap)  # yearly SOH feature (main configuration)
    seg = meta.dropna(subset=['taper_soc_true'])
    rf = RandomForestRegressor(**config.RF_TAPER_PARAMS)
    rf.fit(seg[split_features(config.TAPER_AGING)].to_numpy(float),
           seg['taper_soc_true'].to_numpy())
    return m0, m1, rf, norm, meta


def _lgb_stats(reg):
    booster = reg.model.booster_
    df = booster.trees_to_dataframe()
    n_leaves = int((df['left_child'].isna() & df['right_child'].isna()).sum())
    return booster.num_trees(), n_leaves


def _rf_stats(rf):
    n_leaves = int(sum((t.tree_.children_left == -1).sum() for t in rf.estimators_))
    return rf.n_estimators, n_leaves


def _file_mib(obj):
    with tempfile.NamedTemporaryFile(suffix='.joblib', delete=False) as f:
        path = f.name
    joblib.dump(obj, path, compress=0)
    size = os.path.getsize(path) / MIB
    os.remove(path)
    return size


def main():
    m0, m1, rf, _, meta = fit_fleet_model()
    rows = []
    for name, (n_trees, n_leaves), obj in [
            ('LightGBM power (pre-taper)', _lgb_stats(m0), m0.model.booster_),
            ('LightGBM power (post-taper)', _lgb_stats(m1), m1.model.booster_),
            ('RF taper-onset regressor g', _rf_stats(rf), rf)]:
        rows.append({'sub_model': name, 'size_MiB': _file_mib(obj),
                     'trees': n_trees, 'leaves': n_leaves})
    out = pd.DataFrame(rows)
    # the total is computed from the unrounded sub-model sizes
    out = pd.concat([out, pd.DataFrame([{
        'sub_model': 'Total', 'size_MiB': out['size_MiB'].sum(),
        'trees': out['trees'].sum(), 'leaves': out['leaves'].sum()}])], ignore_index=True)
    out['size_MiB'] = out['size_MiB'].round(3)
    out.to_csv('deployment_footprint.csv', index=False, encoding='utf-8-sig')
    print(f'Fleet-shared model trained on {len(meta)} segments '
          f"({int(meta['taper_soc_true'].notna().sum())} with taper)")
    print(out.to_string(index=False))
    return out


if __name__ == '__main__':
    main()
