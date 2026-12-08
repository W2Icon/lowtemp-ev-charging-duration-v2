"""Ambient temperature alignment and usable battery capacity estimation (Section II).

Ambient temperature: each segment takes the weather record nearest to its start time
(shenyang_weather.xlsx, 3-hourly).

Capacity: within each segment, the first and last SOC levels are dropped, and a 5% SOC
window slides in 1% steps. Each window gives one estimate, the integral of |U*I| over
time between the first arrivals at s and s+5, divided by 5%. Per vehicle, estimates
outside mean +/- 1.96 std are discarded, and yearly and two-year means are reported.

Outputs: segment_temperature.csv, capacity_samples.csv, capacity_summary.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEATHER_XLSX = 'shenyang_weather.xlsx'
VEHICLES = ('2', '9', '16', '19')
SOC_WIN = 5  # SOC window width (%)
SOC_STEP = 1  # window step (%)
CI_Z = 1.96  # outlier bound: mean +/- 1.96 std


def load_weather(path: str = WEATHER_XLSX) -> pd.DataFrame:
    w = pd.read_excel(path, usecols=[0, 1])
    w.columns = ['weather_time', 'ambient_temp']
    w['weather_time'] = pd.to_datetime(w['weather_time'])
    return w.sort_values('weather_time').reset_index(drop=True)


def align_temperature(seg_start: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    seg_start = seg_start.sort_values('start_time')
    out = pd.merge_asof(seg_start, weather,
                        left_on='start_time', right_on='weather_time', direction='nearest')
    return out.drop(columns=['weather_time'])


def segment_capacity_samples(g: pd.DataFrame,
                             soc_win: int = SOC_WIN, soc_step: int = SOC_STEP) -> list[float]:
    g = g.sort_values('time')
    soc = g['SOC'].astype(int)
    levels = np.sort(soc.unique())
    if len(levels) <= 2:
        return []
    g = g[(soc > levels[0]) & (soc < levels[-1])]  # drop the incomplete first and last SOC levels
    if len(g) < 2:
        return []
    t_h = g['time'].astype('int64').to_numpy() / 3.6e12
    p = g['p'].abs().to_numpy()
    E = np.concatenate([[0.0], np.cumsum((p[1:] + p[:-1]) / 2 * np.diff(t_h))])
    soc = g['SOC'].astype(int).to_numpy()
    first_idx = {s: i for i, s in reversed(list(enumerate(soc)))}
    caps = []
    for s in range(soc.min(), soc.max() - soc_win + 1, soc_step):
        if s in first_idx and s + soc_win in first_idx:
            e = E[first_idx[s + soc_win]] - E[first_idx[s]]
            caps.append(e / (soc_win / 100.0))
    return caps


def main() -> pd.DataFrame:
    weather = load_weather()
    all_samples, all_temps, summary = [], [], []
    for veh in VEHICLES:
        df = pd.read_csv(f'data1/{veh}_charge_clean.csv', parse_dates=['time'])

        seg_start = (df.groupby('segment')['time'].min()
                       .rename('start_time').reset_index())
        seg_temp = align_temperature(seg_start, weather)
        seg_temp.insert(0, 'vehicle', veh)
        all_temps.append(seg_temp)
        tmap = seg_temp.set_index('segment')['ambient_temp']

        rows = []
        for seg, g in df.groupby('segment'):
            for cap in segment_capacity_samples(g):
                rows.append(dict(vehicle=veh, segment=seg,
                                 year=g['time'].min().year,
                                 cap_est_kWh=cap, ambient_temp=tmap[seg]))
        smp = pd.DataFrame(rows)

        mu, sd = smp['cap_est_kWh'].mean(), smp['cap_est_kWh'].std()
        keep = smp[(smp['cap_est_kWh'] - mu).abs() <= CI_Z * sd]
        smp['kept'] = (smp['cap_est_kWh'] - mu).abs() <= CI_Z * sd
        all_samples.append(smp)

        m23 = keep.loc[keep['year'] == 2023, 'cap_est_kWh'].mean()
        m24 = keep.loc[keep['year'] == 2024, 'cap_est_kWh'].mean()
        summary.append({'vehicle': veh,
                        'n_window_samples': len(smp), 'n_removed': int(len(smp) - len(keep)),
                        'cap_2023_kWh': round(m23, 2),
                        'cap_2024_kWh': round(m24, 2),
                        'cap_mean_kWh': round(keep['cap_est_kWh'].mean(), 2),
                        'n_2023': int((keep['year'] == 2023).sum()),
                        'n_2024': int((keep['year'] == 2024).sum())})

    pd.concat(all_temps).to_csv('segment_temperature.csv', index=False, encoding='utf-8-sig')
    pd.concat(all_samples).to_csv('capacity_samples.csv', index=False, encoding='utf-8-sig')
    results_df = pd.DataFrame(summary)
    results_df.to_csv('capacity_summary.csv', index=False, encoding='utf-8-sig')
    print(results_df.to_string(index=False))
    print(f"\nSummary table: {results_df.shape[0]} rows x {results_df.shape[1]} columns")
    return results_df


if __name__ == '__main__':
    main()
