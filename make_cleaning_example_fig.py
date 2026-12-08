"""Fig. 1: examples of retained and removed segments in data cleaning.

The rules are taken from data_cleaning.py.
    python make_cleaning_example_fig.py [outdir]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import data_cleaning as dc

HERE = os.path.dirname(os.path.abspath(__file__))
# Times New Roman if installed, otherwise STIX (bundled with matplotlib)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'font.size': 8,
})

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)

LABEL = {'16': 'Veh. 1', '19': 'Veh. 2', '2': 'Veh. 3', '9': 'Veh. 4'}
GREEN, RED = '#2E7D32', '#C62828'

KEPT = [('16', 38), ('19', 56), ('2', 7), ('9', 3), ('9', 2)]
REMOVED = [('19', 62, 'slow'), ('2', 1, 'slow'), ('2', 411, 'short'),
           ('9', 107, 'short'), ('16', 34, 'idle')]
REASON = {'slow': f'mean power < {dc.MIN_MEAN_KW:.0f} kW',
          'short': rf'$\Delta$SOC < {dc.MIN_SOC_DELTA:.0f}%',
          'idle': f'below {dc.P_LOW_KW:.0f} kW from start'}

TEXT_A = {('19', 56): (27, 6.5), ('9', 2): (74, 12), ('9', 3): (8, 74)}
NO_ARROW = {('9', 3)}
TEXT_B = {('2', 1): (65, 5.3), ('19', 62): (65, 3.2), ('16', 34): (65, 1.1)}

_cache = {}


def load(veh):
    if veh not in _cache:
        df = pd.read_csv(os.path.join(HERE, 'data1', f'{veh}_charge.csv'))
        df['time'] = pd.to_datetime(df['time'])
        _cache[veh] = df
    return _cache[veh]


def classify(raw):
    kept = dc.clean_segment(raw)
    if kept.empty:
        return 'idle', kept
    if kept['p'].abs().mean() < dc.MIN_MEAN_KW:
        return 'slow', kept
    if kept['SOC'].max() - kept['SOC'].min() < dc.MIN_SOC_DELTA:
        return 'short', kept
    return 'kept', kept


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.7), sharex=True)
t_minutes = lambda g, t0: (g['time'] - t0).dt.total_seconds() / 60.0

# (a) retained segments, with the trimmed low power tail dashed
for veh, seg in KEPT:
    raw = load(veh).query('segment == @seg').sort_values('time')
    cat, kept = classify(raw)
    assert cat == 'kept', (veh, seg, cat)
    t0 = raw['time'].iloc[0]
    tt, pp = t_minutes(kept, t0), kept['p'].abs()
    ax1.plot(tt, pp, color=GREEN, lw=0.8)
    tail = raw[raw['time'] >= kept['time'].iloc[-1]]
    if len(tail) > 1:
        ax1.plot(t_minutes(tail, t0), tail['p'].abs(), color=RED, lw=0.8, ls=(0, (2, 1.5)))
    ax1.annotate(f'{LABEL[veh]}, {int(kept.SOC.min())}\u2013{int(kept.SOC.max())}% SOC',
                 (tt.iloc[-1], pp.iloc[-1]), fontsize=6, color=GREEN,
                 **(dict(xytext=TEXT_A[(veh, seg)], textcoords='data',
                         arrowprops=None if (veh, seg) in NO_ARROW else
                         dict(arrowstyle='-', color=GREEN, lw=0.4))
                    if (veh, seg) in TEXT_A else dict(xytext=(2, 2), textcoords='offset points')))
ax1.legend(handles=[Line2D([], [], color=GREEN, lw=1.2, label='Retained segment'),
                    Line2D([], [], color=RED, lw=1.2, ls=(0, (2, 1.5)), label='Trimmed tail')],
           loc='upper right', frameon=False, fontsize=6.5, handlelength=2.2)
ax1.set_title('(a) Retained segments', fontsize=8, loc='left')

# (b) removed segments, labeled with the reason for removal
for veh, seg, expect in REMOVED:
    raw = load(veh).query('segment == @seg').sort_values('time')
    cat, _ = classify(raw)
    assert cat == expect, (veh, seg, cat, expect)
    t0 = raw['time'].iloc[0]
    tt, pp = t_minutes(raw, t0), raw['p'].abs()
    ax2.plot(tt, pp, color=RED, lw=0.8)
    ax2.annotate(f'{LABEL[veh]}: {REASON[cat]}', (tt.iloc[-1], pp.iloc[-1]),
                 fontsize=6, color=RED, va='center', zorder=4,
                 bbox=dict(fc='white', ec='none', pad=0.4, alpha=0.85),
                 **(dict(xytext=TEXT_B[(veh, seg)], textcoords='data',
                         arrowprops=dict(arrowstyle='-', color=RED, lw=0.4, shrinkA=0, shrinkB=1))
                    if (veh, seg) in TEXT_B else
                    dict(xytext=(3, 0), textcoords='offset points')))
ax2.set_title('(b) Removed segments', fontsize=8, loc='left')

for ax in (ax1, ax2):
    ax.set_ylabel('Power (kW)')
    ax.set_ylim(0, None)
    ax.tick_params(direction='in', which='both', length=3, top=True, right=True)
    ax.grid(True, color='#d0d0d0', lw=0.4, ls='-')
    ax.set_axisbelow(True)
ax2.set_xlabel('Time since start of charging (min)')
ax2.set_xlim(0, 100)
ax1.set_ylim(0, 80)
fig.tight_layout(pad=0.3, h_pad=0.6)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'fig_cleaning_examples.{ext}'), dpi=300)
print('saved to', OUT)
