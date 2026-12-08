"""Charger power rating of each segment (Section II and Eq. (6)).

The rating is the smallest of 30/40/60/80 kW with P_max <= 1.05 * rating, where P_max is
the peak of the smoothed SOC-indexed power profile. If at least 95% of the segments of a
vehicle fit rating T, its few higher segments are treated as transients and set to T.

Output: tier_classification.csv
"""
from __future__ import annotations

import glob
import os

import pandas as pd

from phase_point_detection import detect_vehicle

TIERS = (30, 40, 60, 80)
DOMINANT_CAP = 0.95  # dominant-rating share


def main(data_dir: str = 'data1', out_csv: str = 'tier_classification.csv') -> pd.DataFrame:
    per_seg = []
    for path in sorted(glob.glob(os.path.join(data_dir, '*_charge_clean.csv'))):
        veh = os.path.basename(path).split('_')[0]
        tbl = detect_vehicle(path, min_points=1, min_mean_kw=0.0)
        tbl.insert(0, 'vehicle', veh)
        per_seg.append(tbl)
    allseg = pd.concat(per_seg, ignore_index=True)

    caps = {}
    for veh, g in allseg.groupby('vehicle', sort=False):
        cap = next((t for t in TIERS if (g['tier_kw'] <= t).sum() / len(g) >= DOMINANT_CAP), None)
        if cap is not None and (g['tier_kw'] > cap).any():
            m = (allseg['vehicle'] == veh) & (allseg['tier_kw'] > cap)
            caps[veh] = (cap, int(m.sum()))
            allseg.loc[m, 'tier_kw'] = cap
    allseg.to_csv(out_csv, index=False, encoding='utf-8-sig')

    rows = []
    for veh, g in allseg.groupby('vehicle', sort=False):
        r = {'vehicle': veh, 'n_segments': len(g)}
        for t in TIERS:
            r[f'tier_{t}kW'] = int((g['tier_kw'] == t).sum())
        r['unclassified_gt80kW'] = int(g['tier_kw'].isna().sum())
        r['n_capped'] = caps.get(veh, (None, 0))[1]
        r['unclassified_peak_range'] = (f"{g.loc[g['tier_kw'].isna(), 'peak_kw'].min():.0f}–"
                          f"{g.loc[g['tier_kw'].isna(), 'peak_kw'].max():.0f}kW"
                          if g['tier_kw'].isna().any() else '—')
        rows.append(r)
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    print(f"\n{len(allseg)} segments, details written to {out_csv}")
    return summary


if __name__ == '__main__':
    main()
