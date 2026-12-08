"""SOC-indexed point-wise discretization (Section III-C).

Each segment yields one sample per 1% SOC interval [s, s+1), with the segment-level
initial conditions and s as features and the charger utilization y(s) as the label.
Empty intervals are skipped. Segment metadata are also returned, including SOC_0,
SOC_f, the ground-truth duration and the SOC-artifact flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .normalizer import Normalizer


def build_samples(df: pd.DataFrame, ambient: pd.Series, norm: Normalizer,
                  tier: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All segments -> (samples, meta).

    y_to_crate = P_rated / E_cap converts the predicted utilization back to C-rate.
    is_phantom marks SOC artifacts: segment energy / Delta SOC deviates from E_cap by more
    than 15%. Such segments are used for training and excluded from evaluation.
    """
    tier = tier or {}
    sample_rows, meta_rows = [], []
    for (veh, seg), g in df.groupby(['veh', 'segment'], sort=False):
        g = g.sort_values('time')
        first = g.iloc[0]
        init_soc = int(first['SOC'])
        init_max_temp = float(first['max_temp'])
        ambient_temp = float(ambient[(veh, seg)])
        final_soc = int(g['SOC'].iloc[-1])
        seg_uid = f'{veh}_{seg}'
        tier_kw = float(tier.get(seg_uid, np.nan))
        tier_crate = tier_kw / norm.e_cap[veh]  # C-rate ceiling c_max
        y_to_crate = norm.to_crate(veh, tier_kw)

        # mean power (as utilization) in each 1% SOC interval
        bucket_p = g.groupby('SOC')['p'].mean()

        for soc in range(init_soc, final_soc + 1, config.SOC_STEP):
            if soc not in bucket_p.index:
                continue
            sample_rows.append((init_soc, init_max_temp, ambient_temp, tier_crate,
                                soc, norm.norm_power(bucket_p[soc], tier_kw),
                                seg_uid, veh))

        # Ground-truth duration t_chg: from the segment start to the first arrival at SOC_f.
        # This matches the integration range [SOC_0, SOC_f) and is independent of each vehicle's
        # termination behavior. t_true_lastrec_min keeps the previous first-to-last-record definition.
        t_true = (g.loc[g['SOC'] >= final_soc, 'time'].iloc[0]
                  - first['time']).total_seconds() / 60.0
        t_true_lastrec = (g['time'].iloc[-1] - first['time']).total_seconds() / 60.0

        t_h = g['time'].astype('int64').to_numpy() / 3.6e12
        e_seg = float(np.trapz(g['p'].to_numpy(), t_h))
        dsoc = (final_soc - init_soc) / 100.0
        seg_cap = e_seg / dsoc if dsoc > 0 else np.nan
        cap_dev = seg_cap / norm.e_cap[veh] - 1.0
        is_phantom = bool(np.isnan(cap_dev) or abs(cap_dev) > config.PHANTOM_DEV)

        meta_rows.append((seg_uid, veh, init_soc, init_max_temp, ambient_temp,
                          tier_kw, tier_crate, y_to_crate, final_soc,
                          t_true, seg_cap, cap_dev, is_phantom, t_true_lastrec,
                          first['time']))

    samples = pd.DataFrame(
        sample_rows,
        columns=config.FEATURES + [config.TARGET, 'seg_uid', 'veh'])
    meta = pd.DataFrame(
        meta_rows,
        columns=['seg_uid', 'veh', 'init_soc', 'init_max_temp', 'ambient_temp',
                 'tier_kw', 'tier_crate', 'y_to_crate', 'target_soc',
                 't_true_min', 'seg_cap_kwh', 'cap_dev', 'is_phantom', 't_true_lastrec_min',
                 't_start'])
    return samples, meta
