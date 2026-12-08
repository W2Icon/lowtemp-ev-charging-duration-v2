"""Plateau onset and taper onset detection on the SOC-indexed power profile (Section III-D1).

For each segment, power is averaged per 1% SOC and smoothed over 3 points.
  1. P_max: maximum of the smoothed profile.
  2. Plateau onset: first SOC with P >= 0.9 * P_max.
  3. Taper onset s*: after the last SOC with P >= 0.9 * P_max (s_last), if the profile
     stays below that level until the end, s* is the first SOC at which the power
     decrease over the next w = 2 points does not exceed 0.02 * P_max.
     A transient drop that recovers to the plateau is not detected as a taper.
  4. Charger power rating: the smallest of 30/40/60/80 kW with P_max <= 1.05 * rating.

    python phase_point_detection.py data1/9_charge.csv -o car9_phase_points.csv
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class PhaseParams:
    smooth_window: int = 3  # smoothing window (points)
    beta: float = 0.90  # plateau threshold: P >= beta * P_max
    w: int = 2  # look-ahead window w (% SOC)
    peak_mode: str = 'max'
    alpha: float = 0.98
    t_cool: float = 40.0
    soc_bounds: tuple = (60, 80, 90)
    tiers: tuple = (30, 40, 60, 80)  # charger power ratings (kW)
    tier_tol: float = 0.05  # allowed overshoot of P_max above the rating
    taper_anchor: str = 'plateau'  # 'plateau' (used in the paper) or 'drop_start' (first point of the descent)
    taper_flat_tol: float = 0.02  # settling tolerance delta: decrease over w points <= delta * P_max


@dataclass
class PhasePoints:
    plateau_onset_soc: Optional[int]
    taper_onset_soc: Optional[int]
    taper_cause: Optional[str]
    taper_cellv_rel: Optional[float]
    taper_temp: Optional[float]
    peak_kw: float
    plateau_kw: Optional[float]
    tier_kw: Optional[int]
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop('diagnostics', None)
        return d


def detect_phase_points(soc: np.ndarray, power: np.ndarray,
                        cell_volt: np.ndarray | None = None,
                        temp: np.ndarray | None = None,
                        params: PhaseParams = PhaseParams()) -> PhasePoints:
    """Detect the plateau onset and taper onset of one segment (SOC ascending, 1% step)."""
    P = params
    soc = np.asarray(soc, dtype=int)
    n = len(soc)
    Ps = pd.Series(np.asarray(power, float)).rolling(
        P.smooth_window, center=True, min_periods=1).mean().values

    Pmax = float(np.nanmax(Ps)) if P.peak_mode == 'max' else float(np.nanpercentile(Ps, 95))
    thr = P.beta * Pmax
    high = Ps >= thr

    plateau_idx = next((i for i in range(1, n) if high[i]), None)

    # taper onset: the profile stays below the plateau level after s_last
    taper_idx = drop_idx = None
    if plateau_idx is not None and high.any():
        last_high = int(np.where(high)[0].max())
        if last_high <= n - 1 - P.w and Ps[-1] < thr:
            drop_idx = min(last_high + 1, n - 1)
            if P.taper_anchor == 'drop_start':
                taper_idx = drop_idx
            else:
                flat = P.taper_flat_tol * Pmax
                taper_idx = next(
                    (j for j in range(drop_idx, n)
                     if Ps[j] - Ps[min(j + P.w, n - 1)] <= flat),
                    n - 1)

    cause = vrel = ttemp = None
    if taper_idx is not None:
        ttemp = float(temp[taper_idx]) if temp is not None else None
        if cell_volt is not None:
            Vmax = float(np.nanmax(cell_volt))
            vrel = float(cell_volt[taper_idx] / Vmax) if Vmax > 0 else None
        s = int(soc[taper_idx])
        if vrel is not None and vrel >= P.alpha:
            cause = 'CV'
        elif ttemp is not None and ttemp >= P.t_cool:
            cause = 'thermal'
        elif min(abs(s - b) for b in P.soc_bounds) <= 2:
            cause = 'SoC'
        else:
            cause = 'other'

    # rating = smallest tier with P_max <= (1 + tier_tol) * tier
    tier = next((t for t in P.tiers if Pmax <= t * (1 + P.tier_tol)), None)
    return PhasePoints(
        plateau_onset_soc=int(soc[plateau_idx]) if plateau_idx is not None else None,
        taper_onset_soc=int(soc[taper_idx]) if taper_idx is not None else None,
        taper_cause=cause, taper_cellv_rel=vrel, taper_temp=ttemp,
        peak_kw=Pmax, plateau_kw=thr if plateau_idx is not None else None,
        tier_kw=tier,
        diagnostics=dict(n=n, beta_threshold=thr,
                         last_high_soc=int(soc[int(np.where(high)[0].max())]) if high.any() else None,
                         taper_drop_start_soc=int(soc[drop_idx]) if drop_idx is not None else None),
    )


def aggregate_session(df: pd.DataFrame):
    agg = (df.assign(p=df['p'].abs()).groupby('SOC')
             .agg(p=('p', 'mean'),
                  V=('max_cell_volt', 'mean') if 'max_cell_volt' in df else ('p', 'size'),
                  T=('max_temp', 'mean') if 'max_temp' in df else ('p', 'size'))
             .sort_index())
    soc = agg.index.values.astype(int)
    V = agg['V'].values.astype(float) if 'max_cell_volt' in df else None
    T = agg['T'].values.astype(float) if 'max_temp' in df else None
    return soc, agg['p'].values.astype(float), V, T


def detect_session(df_session: pd.DataFrame,
                   params: PhaseParams = PhaseParams()) -> PhasePoints:
    soc, p, V, T = aggregate_session(df_session)
    return detect_phase_points(soc, p, V, T, params)


def detect_vehicle(csv_path: str, params: PhaseParams = PhaseParams(),
                   min_points: int = 8, min_mean_kw: float = 15.0) -> pd.DataFrame:
    """Detect phase points for all segments of one vehicle. Returns one row per segment."""
    df = pd.read_csv(csv_path)
    rows = []
    for seg, g in df.groupby('segment'):
        soc, p, V, T = aggregate_session(g)
        if len(soc) < min_points or float(np.mean(p)) < min_mean_kw:
            continue
        r = detect_phase_points(soc, p, V, T, params)
        rows.append(dict(segment=seg, n_soc_points=len(soc),
                         soc_start=int(soc.min()), soc_end=int(soc.max()),
                         mean_kw=round(float(np.mean(p)), 2), **r.to_dict()))
    out = pd.DataFrame(rows)
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Plateau and taper-onset detection on charging profiles')
    ap.add_argument('csv', help='charging CSV of one vehicle (columns segment, SOC, p[, max_cell_volt, max_temp])')
    ap.add_argument('-o', '--out', default=None, help='output CSV path (default: print a summary)')
    ap.add_argument('--peak-mode', choices=['max', 'p95'], default='max')
    ap.add_argument('--beta', type=float, default=0.90)
    ap.add_argument('--alpha', type=float, default=0.98)
    ap.add_argument('--min-mean-kw', type=float, default=15.0)
    ap.add_argument('--min-points', type=int, default=8)
    ap.add_argument('--taper-anchor', choices=['plateau', 'drop_start'], default='plateau',
                    help="taper anchor: plateau = first point of the plateau after the drop (default) | drop_start = first point of the drop")
    a = ap.parse_args()
    prm = PhaseParams(peak_mode=a.peak_mode, beta=a.beta, alpha=a.alpha,
                      taper_anchor=a.taper_anchor)
    tbl = detect_vehicle(a.csv, prm, min_points=a.min_points, min_mean_kw=a.min_mean_kw)
    print(f'segments={len(tbl)}  with_plateau={tbl.plateau_onset_soc.notna().sum()}  '
          f'with_taper={tbl.taper_onset_soc.notna().sum()}  neither='
          f'{(tbl.plateau_onset_soc.isna() & tbl.taper_onset_soc.isna()).sum()}')
    if len(tbl) and tbl.taper_onset_soc.notna().any():
        tt = tbl[tbl.taper_onset_soc.notna()]
        print(f'median taper SOC={tt.taper_onset_soc.median():.0f}  causes={tt.taper_cause.value_counts().to_dict()}')
    if a.out:
        tbl.to_csv(a.out, index=False)
        print(f'Written to {a.out}')
    else:
        print(tbl.head(10).to_string(index=False))
