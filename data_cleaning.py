"""Charging-segment cleaning (Section II, Fig. 1).

For each segment:
  1. Trim the low power tail: cut from the first run of 3 records with |p| < 2 kW.
  2. Recompute the segment end time and duration after trimming.
  3. Remove AC slow charging and short segments: mean |p| < 10 kW or Delta SOC < 5%.

    python data_cleaning.py
    python data_cleaning.py data1/9_charge.csv -o data1/9_charge_clean.csv
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

P_LOW_KW = 2.0  # low power threshold (kW)
N_LOW = 3  # consecutive low power records
MIN_MEAN_KW = 10.0  # AC slow charging: mean |p| below 10 kW
MIN_SOC_DELTA = 5.0  # minimum SOC gain (%)


def clean_segment(g: pd.DataFrame, p_low: float = P_LOW_KW, n_low: int = N_LOW) -> pd.DataFrame:
    """Cut the segment at the first run of n_low records with |p| < p_low (empty if it starts low)."""
    g = g.sort_values('time')
    low = g['p'].abs().lt(p_low).to_numpy()
    run = low.copy()
    for k in range(1, n_low):
        run[:len(run) - k] &= low[k:]
    run[len(run) - n_low + 1:] = False
    if run.any():
        cut = int(np.argmax(run))
        return g.iloc[:cut]
    return g


def clean_vehicle(df: pd.DataFrame,
                  p_low: float = P_LOW_KW, n_low: int = N_LOW,
                  min_mean_kw: float = MIN_MEAN_KW,
                  min_soc_delta: float = MIN_SOC_DELTA) -> tuple[pd.DataFrame, dict]:
    """Clean the raw records of one vehicle. Returns (df_clean, stats)."""
    stats = {'n_rows_raw': len(df), 'n_segments_raw': df['segment'].nunique()}

    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])

    df = (df.groupby('segment', group_keys=False, sort=False)
            .apply(clean_segment, p_low=p_low, n_low=n_low))
    stats['n_rows_trimmed'] = len(df)
    stats['n_segments_trimmed'] = df['segment'].nunique()
    stats['n_segments_emptied'] = stats['n_segments_raw'] - stats['n_segments_trimmed']

    grp = df.groupby('segment')['time']
    df['end_time'] = grp.transform('max')
    df['duration'] = (grp.transform('max') - grp.transform('min')).dt.total_seconds() / 60.0

    seg = df.groupby('segment').agg(mean_kw=('p', lambda s: s.abs().mean()),
                                    soc_delta=('SOC', lambda s: s.max() - s.min()))
    slow = seg[(seg['mean_kw'] < min_mean_kw) | (seg['soc_delta'] < min_soc_delta)].index
    df = df[~df['segment'].isin(slow)]
    stats['n_slow_removed'] = len(slow)
    stats['n_segments_final'] = df['segment'].nunique()
    stats['n_rows_final'] = len(df)
    return df, stats


def clean_file(csv_path: str, out_path: str | None = None, **kw) -> tuple[pd.DataFrame, dict]:
    df_clean, stats = clean_vehicle(pd.read_csv(csv_path), **kw)
    if out_path:
        df_clean.to_csv(out_path, index=False)
    return df_clean, stats


def main(data_dir: str = 'data1') -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(data_dir, '*_charge.csv'))):
        if path.endswith('_clean.csv'):
            continue
        veh = os.path.basename(path).split('_')[0]
        out = path.replace('.csv', '_clean.csv')
        _, stats = clean_file(path, out)
        rows.append({'vehicle': veh, **stats, 'output_file': os.path.basename(out)})
        print(f"Vehicle {veh}: segments {stats['n_segments_raw']}->{stats['n_segments_final']} "
              f"(emptied {stats['n_segments_emptied']}, AC slow charging removed {stats['n_slow_removed']}), "
              f"rows {stats['n_rows_raw']}->{stats['n_rows_final']}")
    summary = pd.DataFrame(rows)
    print(f"\nCleaning summary: {summary.shape[0]} vehicles")
    print(summary.to_string(index=False))
    return summary


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Charging data cleaning (low-power tail trimming and AC slow charging removal)')
    ap.add_argument('csv', nargs='?', default=None, help='CSV of one vehicle; by default all vehicles in data1/ are processed')
    ap.add_argument('-o', '--out', default=None, help='output path in single-vehicle mode')
    ap.add_argument('--data-dir', default='data1')
    a = ap.parse_args()
    if a.csv:
        _, st = clean_file(a.csv, a.out or a.csv.replace('.csv', '_clean.csv'))
        print(st)
    else:
        main(a.data_dir)
