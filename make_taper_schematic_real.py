"""Fig. 5: taper onset and the two charging stages on a real segment (Veh. 4, segment 165).

    python make_taper_schematic_real.py [--veh 9 --seg 165] [--outdir <dir>]
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phase_point_detection import aggregate_session, detect_phase_points, PhaseParams

ap = argparse.ArgumentParser()
ap.add_argument('--veh', default='9')
ap.add_argument('--seg', type=int, default=165)
ap.add_argument('--outdir', default='.', help='output directory (default: current directory)')
a = ap.parse_args()

df = pd.read_csv(f'data1/{a.veh}_charge_clean.csv')
g = df[df.segment == a.seg]
soc, p, V, T = aggregate_session(g)
Ps = pd.Series(p).rolling(3, center=True, min_periods=1).mean().values
r = detect_phase_points(soc, p, V, T, PhaseParams())
Pmax, thr = r.peak_kw, 0.90 * r.peak_kw
s_taper = r.taper_onset_soc
s_last = r.diagnostics['last_high_soc']
taper_idx = int(np.where(soc == s_taper)[0][0])
last_idx = int(np.where(soc == s_last)[0][0])
print(f'veh{a.veh} seg{a.seg}: Pmax={Pmax:.1f} thr={thr:.1f} '
      f'last_high={s_last} drop_start={r.diagnostics["taper_drop_start_soc"]} '
      f'taper={s_taper} cause={r.taper_cause}')

C_PRE, C_POST, C_GREY = '#1f77b4', '#d62728', '0.45'
from matplotlib import font_manager as _fm
# Times New Roman if installed, otherwise STIX (bundled with matplotlib)
_HAVE_TNR = any(f.name == 'Times New Roman' for f in _fm.fontManager.ttflist)
plt.rcParams.update({'font.size': 13, 'axes.linewidth': 0.8,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral'],
                     'xtick.direction': 'in', 'ytick.direction': 'in'})
if _HAVE_TNR:
    plt.rcParams.update({'mathtext.fontset': 'custom',
                         'mathtext.rm': 'Times New Roman',
                         'mathtext.it': 'Times New Roman:italic',
                         'mathtext.bf': 'Times New Roman:bold'})
else:
    plt.rcParams['mathtext.fontset'] = 'stix'
fig, ax = plt.subplots(figsize=(7.2, 4.2))

pre = soc <= s_taper
ax.plot(soc[pre], Ps[pre], color=C_PRE, lw=2.2, solid_capstyle='round',
        zorder=3, label='Pre-taper stage')
ax.plot(soc[~pre | (soc == s_taper)], Ps[~pre | (soc == s_taper)],
        color=C_POST, lw=2.2, solid_capstyle='round', zorder=3,
        label='Post-taper stage')
ax.axvspan(soc[0], s_taper, color=C_PRE, alpha=0.06)
ax.axvspan(s_taper, soc[-1], color=C_POST, alpha=0.06)

ax.axhline(Pmax, color=C_GREY, lw=0.8, ls=':')
ax.text(soc[-1] - 2, Pmax + 1.0, r'$P_{\max}$', color=C_GREY, ha='right', va='bottom')
ax.axhline(thr, color=C_GREY, lw=1.0, ls='--')
ax.text(soc[0] + 1, thr - 1.2, r'$\beta P_{\max}$  ($\beta=0.90$)', color=C_GREY, va='top')

ax.plot(s_last, Ps[last_idx], 'o', ms=7, mfc='white', mec=C_PRE, mew=1.8, zorder=5)
ax.annotate('$s_{\\mathrm{last}}$: last interval with\n' + r'$\tilde{P}(s) \geq \beta P_{\max}$',
            xy=(s_last, Ps[last_idx] + 0.6), xytext=(s_last - 14, Ps[last_idx] + 6),
            arrowprops=dict(arrowstyle='->', color='0.3', lw=1.0),
            ha='center', fontsize=11.5, color='0.25')

# taper onset s*
ax.axvline(s_taper, color='0.2', lw=1.2, ls='--')
ax.plot(s_taper, Ps[taper_idx], 's', ms=7, mfc='white', mec=C_POST, mew=1.8, zorder=5)
ax.annotate('taper onset $s^{*}$\n(first interval of the lower-power plateau:\n'
            r'$\tilde{P}(s) - \tilde{P}(\min(s+w\Delta s,\, s_{\mathrm{end}})) \leq \delta P_{\max}$,'
            '\n' r'$w{=}2$, $\delta{=}0.02$)',
            xy=(s_taper - 0.5, Ps[taper_idx] - 1.5), xytext=(soc[0] + 12.5, 9),
            arrowprops=dict(arrowstyle='->', color='0.3', lw=1.0,
                            connectionstyle='arc3,rad=-0.2'),
            fontsize=11.5, color='0.25')

ax.text((soc[0] + s_taper) / 2, 2.5, 'Pre-taper  $\\rightarrow$  $M_1$',
        ha='center', color=C_PRE, fontsize=13, fontweight='bold')
ax.text((s_taper + soc[-1]) / 2, 2.5, 'Post-taper  $\\rightarrow$  $M_2$',
        ha='center', color=C_POST, fontsize=13, fontweight='bold')

ax.set_xlabel('SOC (%)')
ax.set_ylabel('Charging power (kW)')
ax.set_xlim(soc[0], soc[-1])
ax.set_ylim(0, Pmax * 1.19)
ax.legend(loc='upper right', bbox_to_anchor=(0.995, 0.76), frameon=False, fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
import os
os.makedirs(a.outdir, exist_ok=True)
fig.savefig(os.path.join(a.outdir, 'taper_schematic_real.pdf'))
fig.savefig(os.path.join(a.outdir, 'taper_schematic_real.png'), dpi=300)
print(f'saved: {a.outdir}/taper_schematic_real.pdf / .png')
