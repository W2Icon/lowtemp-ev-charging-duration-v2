"""Battery-aging features for the taper-onset regressor g (Section III-D3).

The data cover two winters (2023 and 2024). The paper uses 'soh_year': the yearly
capacity of a vehicle divided by its 2023 capacity, where capacity is the median of the
5% SOC window estimates (capacity_samples.csv). Inside cross-validation it is computed
from the training segments of each fold only, so no test information leaks.
'days' and 'soh_roll' are alternative aging proxies compared in the ablation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

ROLL_DAYS = 30
ROLL_MIN = 3


def add_static(meta: pd.DataFrame, e_cap: dict) -> pd.DataFrame:
    meta = meta.copy()
    meta['t_days'] = (meta['t_start'] - meta.groupby('veh')['t_start'].transform('min')
                      ).dt.total_seconds() / 86400.0
    roll = pd.Series(np.nan, index=meta.index)
    for veh, g in meta.groupby('veh'):
        g = g.sort_values('t_start')
        ok = g[g['cap_dev'].abs() <= config.PHANTOM_DEV]
        for i, r in g.iterrows():
            past = ok[ok['t_start'] < r.t_start]
            win = past[past['t_start'] >= r.t_start - pd.Timedelta(days=ROLL_DAYS)]
            use = win if len(win) >= ROLL_MIN else past
            if len(use):
                roll[i] = use['seg_cap_kwh'].median() / e_cap[veh]
    meta['soh_roll'] = roll
    return meta


def load_window_caps() -> pd.DataFrame:
    cs = pd.read_csv(config.ROOT / 'capacity_samples.csv', dtype={'vehicle': str})
    return pd.DataFrame({'seg_uid': cs['vehicle'] + '_' + cs['segment'].astype(str),
                         'year': cs['year'].astype(int), 'cap': cs['cap_est_kWh']})


def soh_year_map(train_segs, win_caps: pd.DataFrame) -> dict:
    """Training segments -> {(vehicle, year): yearly capacity / 2023 capacity}."""
    w = win_caps[win_caps['seg_uid'].isin(set(train_segs))].copy()
    w['veh'] = w['seg_uid'].str.split('_').str[0]
    med = w.groupby(['veh', 'year'])['cap'].median()
    out = {}
    for (veh, yr), c in med.items():
        base = med.get((veh, 2023), med.xs(veh).iloc[0])
        out[(veh, yr)] = float(c / base)
    return out


def split_features(aging: str | None) -> list:
    """Input columns of the taper-onset regressor: initial conditions plus an optional aging feature."""
    return config.TAPER_INIT_FEATURES + ([config.AGING_COL[aging]] if aging else [])


def prepare(meta: pd.DataFrame, aging: str | None, e_cap: dict | None = None,
            train_segs=None) -> pd.DataFrame:
    if aging in ('days', 'soh_roll') and config.AGING_COL[aging] not in meta:
        meta = add_static(meta, e_cap)
    if aging == 'soh_year':
        segs = meta['seg_uid'] if train_segs is None else train_segs
        meta = apply_soh_year(meta, soh_year_map(segs, load_window_caps()))
    return meta


def apply_soh_year(meta: pd.DataFrame, mp: dict) -> pd.DataFrame:
    yr = meta['t_start'].dt.year
    return meta.assign(soh_year=[mp.get((v, y), 1.0) for v, y in zip(meta['veh'], yr)])
