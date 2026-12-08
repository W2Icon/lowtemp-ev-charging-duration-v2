"""Data loaders: cleaned segments, ambient temperature, usable capacity and charger power rating."""
from __future__ import annotations

import pandas as pd

from . import config


def load_ecap() -> dict[str, float]:
    """Usable battery capacity E_cap (kWh) of each vehicle, the two-year mean estimate."""
    cap = pd.read_csv(config.CAPACITY_CSV, dtype={'vehicle': str})
    return cap.set_index('vehicle')['cap_mean_kWh'].to_dict()


def load_ambient() -> pd.Series:
    """(vehicle, segment) -> ambient temperature at the segment start."""
    t = pd.read_csv(config.SEGMENT_TEMP_CSV, dtype={'vehicle': str})
    return t.set_index(['vehicle', 'segment'])['ambient_temp']


def load_tier() -> dict[str, float]:
    """seg_uid -> charger power rating P_rated (kW) from tier_classification.csv."""
    t = pd.read_csv(config.TIER_CSV, dtype={'vehicle': str})
    seg_uid = t['vehicle'] + '_' + t['segment'].astype(str)
    return dict(zip(seg_uid, t['tier_kw']))


def load_segments() -> pd.DataFrame:
    """All cleaned charging records with a unique segment ID seg_uid = '<vehicle>_<segment>'."""
    parts = []
    for veh in config.VEHICLES:
        df = pd.read_csv(config.DATA_DIR / f'{veh}_charge_clean.csv',
                         usecols=['time', 'SOC', 'p', 'max_temp', 'segment'],
                         parse_dates=['time'])
        df['veh'] = veh
        df['seg_uid'] = veh + '_' + df['segment'].astype(str)
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out['SOC'] = out['SOC'].astype(int)
    out['p'] = out['p'].abs()  # charging power as a positive value
    return out
