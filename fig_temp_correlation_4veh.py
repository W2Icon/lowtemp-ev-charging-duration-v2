"""Fig. 2: initial battery temperature against ambient temperature for the four vehicles.

    python fig_temp_correlation_4veh.py --outdir <dir>
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TEMP = ROOT / "segment_temperature.csv"
VEHICLES = (("Veh. 1", "16"), ("Veh. 2", "19"), ("Veh. 3", "2"), ("Veh. 4", "9"))
COLOR_PTS = "#6c8ebf"
COLOR_FIT = "#c0392b"

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default=".")
out = Path(ap.parse_args().outdir)
out.mkdir(parents=True, exist_ok=True)

# Times New Roman if installed, otherwise STIX (bundled with matplotlib)
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral'],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.unicode_minus": True,
})

temp = pd.read_csv(TEMP)
tables = {}
for name, veh in VEHICLES:
    raw = pd.read_csv(ROOT / "data1" / f"{veh}_charge_clean.csv")
    init_batt = raw.sort_values(["segment", "time"]).groupby("segment")["max_temp"].first()
    st = temp[temp["vehicle"] == int(veh)].set_index("segment")
    j = st.join(init_batt.rename("init_batt"), how="inner").dropna(subset=["init_batt", "ambient_temp"])
    tables[name] = j.rename(columns={"ambient_temp": "ambient"})[["ambient", "init_batt"]]

allx = pd.concat([t["ambient"] for t in tables.values()])
ally = pd.concat([t["init_batt"] for t in tables.values()])
lo = float(np.floor(min(allx.min(), ally.min()) / 5) * 5) - 2
hi = float(np.ceil(max(allx.max(), ally.max()) / 5) * 5) + 2

fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.98), sharex=True, sharey=True)
fig.subplots_adjust(left=0.075, right=0.995, top=0.915, bottom=0.165, wspace=0.08)
rows = []
for k, (ax, (name, veh)) in enumerate(zip(axes, VEHICLES)):
    t = tables[name]
    x, y = t["ambient"].to_numpy(float), t["init_batt"].to_numpy(float)
    ax.scatter(x, y, s=9, color=COLOR_PTS, alpha=0.55, edgecolor="black", linewidth=0.2)
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    xs = np.linspace(lo, hi, 100)
    ax.plot(xs, slope * xs + intercept, color=COLOR_FIT, lw=1.2, zorder=4)
    ax.plot([lo, hi], [lo, hi], color="gray", lw=0.6, ls="--", alpha=0.6, zorder=2)
    lab = f"$r$ = {r:.2f}\nslope = {slope:.2f}\n$n$ = {len(x)}"
    ax.text(0.05, 0.95, lab, transform=ax.transAxes, ha="left", va="top", fontsize=7,
            linespacing=1.15,
            bbox=dict(facecolor="white", edgecolor="gray", boxstyle="round,pad=0.25", linewidth=0.5))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-20, 0, 20, 40]); ax.set_yticks([-20, 0, 20, 40])
    ax.tick_params(direction="in", length=2.5, labelsize=7)
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_title(f"({'abcd'[k]}) {name}", fontsize=8, pad=3)
    ax.set_xlabel("Ambient temperature (°C)", fontsize=7.5, labelpad=1.5)
    rows.append({"veh_id": veh, "n": len(x), "pearson_r": r, "slope": slope, "intercept": intercept})
axes[0].set_ylabel("Initial battery temperature (°C)", fontsize=7.5, labelpad=1.5)

for ext in ("pdf", "png"):
    fig.savefig(out / f"fig_temp_correlation_4veh.{ext}", dpi=300)
print(pd.DataFrame(rows).to_string(index=False))
print("saved", out / "fig_temp_correlation_4veh.pdf")
