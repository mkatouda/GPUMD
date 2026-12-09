"""Figures for the DR-010 slides. Schematic values only (not real data).
Usage: python make_figures.py <out_dir>"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Noto Sans CJK JP", "mathtext.fontset": "dejavusans", "savefig.dpi": 220})
OUT = sys.argv[1]
BLUE, ORANGE, GRAY, GREEN, INK = "#2b6cb0", "#dd7a1f", "#8a8f98", "#2f9e6b", "#1f2933"
LABELS = ["A1", "A2", "A3", "B1", "B2", "B3"]
true = np.array([1.0, 1.3, 0.7, -1.0, -0.6, -1.4])
ref = true + 0.35
pred = true + np.array([0.05, -0.08, 0.06, -0.04, 0.07, -0.05]) - 0.30
elem = np.array([0, 0, 0, 1, 1, 1])


def dev(z):
    o = z.copy()
    for e in (0, 1):
        o[elem == e] -= z[elem == e].mean()
    return o


def style(a, ylim, title, ylabel=None):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.axhline(0, color=INK, lw=1)
    a.set_ylim(*ylim)
    a.set_title(title, fontsize=13, pad=6)
    a.tick_params(labelsize=11)
    if ylabel:
        a.set_ylabel(ylabel, fontsize=12)


def pair(a, r, p, labels=LABELS):
    x = np.arange(len(r))
    a.bar(x - 0.2, r, 0.38, color=BLUE, label="参照 (DFT)")
    a.bar(x + 0.2, p, 0.38, color=ORANGE, label="予測 (モデル)")
    a.set_xticks(x)
    a.set_xticklabels(labels)


# D1: problem
fig, ax = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
pair(ax[0], ref, pred)
style(ax[0], (-2.3, 2.5), "生の BEC（模式図）", "Z（任意単位）")
ax[0].legend(fontsize=11, frameon=False, loc="upper right", ncol=1)
ax[0].text(0.02, 0.04, f"和:  参照 {ref.sum():+.2f}   予測 {pred.sum():+.2f}   （理想は 0）", transform=ax[0].transAxes,
           fontsize=11, color=GRAY)
x = np.arange(6)
ax[1].bar(x - 0.2, pred - ref, 0.38, color=GRAY, label="絶対値の誤差")
ax[1].bar(x + 0.2, dev(pred) - dev(ref), 0.38, color=GREEN, label="偏差の誤差")
ax[1].set_xticks(x)
ax[1].set_xticklabels(LABELS)
style(ax[1], (-1.0, 0.4), "予測 − 参照", None)
ax[1].legend(fontsize=11, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/D1_problem.png")
plt.close(fig)

# D2: stage 1
fig, ax = plt.subplots(1, 3, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1, 1]})
for a, z, col, t in ((ax[0], ref, BLUE, "参照: 生の Z と元素平均"), (ax[1], pred, ORANGE, "予測: 生の Z と元素平均")):
    a.bar(x, z, 0.6, color=col)
    for e, (lo, hi) in enumerate(((-0.4, 2.4), (2.6, 5.4))):
        a.hlines(z[elem == e].mean(), lo, hi, color=INK, ls="--", lw=1.5)
    a.set_xticks(x)
    a.set_xticklabels(LABELS)
    style(a, (-2.3, 2.3), t)
    a.title.set_fontsize(11.5)
pair(ax[2], dev(ref), dev(pred))
style(ax[2], (-1.0, 1.0), r"偏差 $\tilde{Z}$ の比較")
ax[2].legend(fontsize=9.5, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(f"{OUT}/D2_stage1.png")
plt.close(fig)

# D3: stage 2
zp = np.array([1.0, 1.3, 0.7, -1.0, -0.6, -1.4]) + 0.2
zm = np.array([0.8, 1.45, 0.6, -0.8, -0.7, -1.35]) - 0.25
zp_t, zm_t = zp - zp.mean(), zm - zm.mean()
dz_ref = (zp_t - zm_t) / 2
dz_pred = dz_ref + np.array([0.03, -0.04, 0.02, 0.04, -0.02, 0.03])
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
ax[0].bar(x - 0.2, zp_t, 0.38, color="#6b9bd1", label=r"$\tilde{Z}(+)$")
ax[0].bar(x + 0.2, zm_t, 0.38, color="#e7a66a", label=r"$\tilde{Z}(-)$")
ax[0].set_xticks(x)
ax[0].set_xticklabels(LABELS)
style(ax[0], (-1.9, 1.9), "各構造から全原子の平均を引く（参照）")
ax[0].title.set_fontsize(12)
ax[0].legend(fontsize=11, frameon=False, loc="upper right")
pair(ax[1], dz_ref, dz_pred)
style(ax[1], (-0.6, 0.6), r"ペア差 $\Delta Z=[\tilde{Z}(+)-\tilde{Z}(-)]/2$")
ax[1].title.set_fontsize(12)
ax[1].legend(fontsize=10, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/D3_stage2.png")
plt.close(fig)


# D4: equations
def eq(name, lines, size=20, gap=0.7):
    f = plt.figure(figsize=(9, gap * len(lines) + 0.1))
    n = len(lines)
    for i, s in enumerate(lines):
        f.text(0.5, 1 - (i + 0.5) / n, s, ha="center", va="center", fontsize=size)
    f.savefig(f"{OUT}/{name}.png", bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close(f)


eq("D4_loss", [
    r"$L=L_E+L_F+L_V+\lambda_z L_z+\lambda_{z\_dev}L_{z\_dev}+\lambda_{dz}L_{dz}$",
    r"$\tilde Z_a=Z_a-\langle Z\rangle_{e(a)},\quad L_{z\_dev}=\mathrm{RMSE}(\tilde Z_{\rm pred}-\tilde Z_{\rm ref})$",
    r"$\Delta Z=[\tilde Z(+)-\tilde Z(-)]/2,\quad L_{dz}=\mathrm{RMSE}(\Delta Z_{\rm pred}-\Delta Z_{\rm ref})$"],
   size=17, gap=0.75)
print("ok")
