"""Fig. 6: vehicle-stratified, segment-grouped five-fold cross-validation scheme (schematic, no data)."""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

# Times New Roman if installed, otherwise STIX (bundled with matplotlib)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral'],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

VEH = ["Veh. 1", "Veh. 2", "Veh. 3", "Veh. 4"]
PROP = [0.28, 0.24, 0.26, 0.22]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
VAL_EDGE = "#B2182B"
GRAY = "#444444"
N = 5

fig, ax = plt.subplots(figsize=(10.5, 7.6))
ax.set_xlim(0, 10.6)
ax.set_ylim(1.1, 10.6)
ax.axis("off")


def arrow(x0, y0, x1, y1, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=GRAY, linewidth=1.4,
                                 shrinkA=0, shrinkB=0, **kw))


def fold_bar(x, y, w, h, k=None):
    cx = x
    for p, c in zip(PROP, COLORS):
        bw = p * w
        sw = bw / N
        for j in range(N):
            if k is not None and j == k:
                ax.add_patch(mpatches.Rectangle((cx + j * sw, y), sw, h,
                             facecolor=c, edgecolor="white",
                             linewidth=0.5, zorder=2))
                ax.add_patch(mpatches.Rectangle((cx + j * sw, y), sw, h,
                             facecolor="none", edgecolor=VAL_EDGE,
                             linewidth=1.8, zorder=4))
            else:
                ax.add_patch(mpatches.Rectangle((cx + j * sw, y), sw, h,
                             facecolor=c, alpha=0.35, edgecolor="white",
                             linewidth=0.5, zorder=2))
        ax.add_patch(mpatches.Rectangle((cx, y), bw, h, facecolor="none",
                     edgecolor=GRAY, linewidth=1.0, zorder=3))
        cx += bw


bx, bw_, by, bh = 0.95, 6.15, 9.55, 0.55
cx = bx
for p, c, name in zip(PROP, COLORS, VEH):
    ax.add_patch(mpatches.Rectangle((cx, by), p * bw_, bh, facecolor=c,
                 edgecolor="white", linewidth=0.8, zorder=2))
    ax.text(cx + p * bw_ / 2, by + bh / 2, name, ha="center", va="center",
            fontsize=12.5, color="white", fontweight="bold")
    cx += p * bw_
ax.add_patch(mpatches.Rectangle((bx, by), bw_, bh, facecolor="none",
             edgecolor=GRAY, linewidth=0.8, zorder=3))
ax.text(bx + bw_ / 2, by - 0.26,
        "Sampling unit: charging segment — never split across folds",
        ha="center", va="top", fontsize=12, style="italic", color="#777777")

xc = bx + bw_ / 2
arrow(xc, by - 0.55, xc, by - 1.05)
ax.text(xc, by - 1.18,
        "Vehicle-stratified, segment-grouped five-fold cross-validation\n"
        "each vehicle split 80:20 (train:test) in every fold",
        ha="center", va="top", fontsize=13, color=GRAY, linespacing=1.5)

x0, W, H = 0.95, 6.15, 0.5
row_y = [6.55, 5.8, 5.05, 4.3, 3.55]

for k, y in enumerate(row_y):
    ax.text(x0 - 0.18, y + H / 2, f"Fold {k + 1}",
            ha="right", va="center", fontsize=14.5)
    fold_bar(x0, y, W, H, k=k)

vx0, vx1 = x0, x0 + PROP[0] * W
vs = (vx1 - vx0) / N
yb = row_y[0] + H + 0.10
def bracket(xa, xb, y, color, label, ty):
    ax.plot([xa, xa, xb, xb], [y - 0.05, y, y, y - 0.05],
            color=color, lw=1.1, solid_capstyle="round", clip_on=False)
    ax.text((xa + xb) / 2, ty, label, ha="center", va="bottom",
            fontsize=12, color=color)

bracket(vx0, vx0 + vs - 0.02, yb + 0.14, VAL_EDGE, "20%\ntest", yb + 0.20)
bracket(vx0 + vs + 0.02, vx1, yb + 0.14, GRAY, "80% train", yb + 0.34)

handles = [
    mpatches.Patch(facecolor="#B9C6DE", edgecolor=GRAY, linewidth=0.8,
                   label="training subset (80% of each vehicle)"),
    mpatches.Patch(facecolor="#4C72B0", edgecolor=VAL_EDGE, linewidth=1.8,
                   label="held-out test subset (20% of each vehicle)"),
]
XLIM_R = x0 + W + 0.2
ax.legend(handles=handles, loc="upper center",
          bbox_to_anchor=((x0 + W / 2) / XLIM_R, (3.35 - 2.4) / (10.6 - 2.4)),
          ncol=2, frameon=False, fontsize=12.5, handlelength=1.6,
          handleheight=1.1, columnspacing=1.8, labelcolor=GRAY)

ax.set_xlim(0, x0 + W + 0.2)
ax.set_ylim(2.4, by + bh + 0.12)

fig.savefig("fig_cv_scheme.pdf", bbox_inches="tight")
fig.savefig("fig_cv_scheme.png", dpi=300, bbox_inches="tight")
print("saved")
