"""Infographic for the work report: BEC deviation loss (DR-010).
Schematic values only (not real data). Run: python make_infographic.py
Output: ../figures/fig_bec_dev_loss_concept.png (2400x1350 px)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["mathtext.fontset"] = "dejavusans"

BLUE, ORANGE, GRAY, GREEN, INK = "#2b6cb0", "#dd7a1f", "#8a8f98", "#2f9e6b", "#1f2933"
PALE = {"A": "#f4f7fb", "B": "#f6fbf8", "C": "#faf6f0"}
W, H = 240, 135

fig = plt.figure(figsize=(24, 13.5), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, fc, ec="#c9d2dc", lw=2, r=2.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))


def text(x, y, s, size=18, color=INK, weight="normal", ha="left", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)


def arrow(p, q, color=INK, lw=3, style="-|>", ms=22, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def inset(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(labelsize=12, length=3)
    a.patch.set_alpha(0)
    return a


# schematic data: 6 atoms, element A (0-2) and B (3-5)
true = np.array([1.0, 1.3, 0.7, -1.0, -0.6, -1.4])
ref = true + 0.35                       # reference has an ASR offset
pred = true + np.array([0.05, -0.08, 0.06, -0.04, 0.07, -0.05]) - 0.30  # model: other offset
elem = np.array([0, 0, 0, 1, 1, 1])


def dev(z):
    out = z.copy()
    for e in (0, 1):
        out[elem == e] -= z[elem == e].mean()
    return out


def bars(a, vals_ref, vals_pred, ylim, hline=None, labels=True):
    xs = np.arange(6)
    a.bar(xs - 0.2, vals_ref, 0.38, color=BLUE, label="参照 (DFT)")
    a.bar(xs + 0.2, vals_pred, 0.38, color=ORANGE, label="予測 (モデル)")
    a.axhline(0, color=INK, lw=1)
    a.set_ylim(*ylim); a.set_xticks(xs)
    a.set_xticklabels(["A1", "A2", "A3", "B1", "B2", "B3"] if labels else [""] * 6)


# ---------------- title ----------------
text(W / 2, 129, "NEP の BEC 偏差損失:「ずれ」に左右されない量で Born 有効電荷を学習する", 31, weight="bold", ha="center")
text(W / 2, 123.3, "DR-010  /  nep.in キーワード  lambda_z_dev(段階 1)・ lambda_dz(段階 2)", 17, GRAY, ha="center")

# ---------------- panel A ----------------
box(3, 6, 70, 112, PALE["A"])
text(7, 112, "A  何が問題か", 22, weight="bold")
text(7, 105.5, "BEC  Z", 18, weight="bold", color=BLUE)
text(19.5, 105.5, "= 原子が動いたときの分極の変化", 15)
text(7, 101.3, "(原子ごとの 3×3 テンソル)", 14, GRAY)

# schematic molecule with arrows
pts = {"A1": (14, 90), "A2": (27, 94), "B1": (21, 82), "B2": (36, 86)}
for (a, b) in (("A1", "B1"), ("A2", "B1"), ("A2", "B2")):
    ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color="#b8c2cc", lw=4, zorder=1)
for k, (px, py) in pts.items():
    col = "#6b9bd1" if k[0] == "A" else "#e7a66a"
    ax.add_patch(Circle((px, py), 2.6, fc=col, ec=INK, lw=1.5, zorder=2))
    arrow((px, py), (px + (3 if k[0] == "A" else -3.5), py + (5 if k[0] == "A" else -4.5)),
          color=GREEN, lw=3, ms=18, zorder=3)
text(48, 91, "各原子に\nBEC(緑の矢印)", 14, GRAY)

text(7, 74, "理想: 全原子の和はゼロ(音響和則 ASR)", 15, weight="bold")
text(7, 69.7, r"$\sum_a Z_a = 0$", 17)
a1 = inset(11, 38, 56, 27)
bars(a1, ref, pred, (-2.2, 2.2))
a1.legend(fontsize=12, loc="lower left", frameon=False, ncol=1, bbox_to_anchor=(0.0, -0.02))
a1.set_title("生の BEC(模式図)", fontsize=13, color=GRAY, pad=3)
box(8, 17, 60, 15, "#fff4e0", ec=ORANGE)
text(38, 28.2, "参照にも予測にも、バラバラな", 15, ha="center")
text(38, 24.2, "一様なずれ δ が乗る(和がゼロにならない)", 15, ha="center")
text(38, 19.8, "→ 絶対値で合わせると、ずれまで学習してしまう", 14.5, ORANGE, ha="center", weight="bold")
text(7, 11, r"従来:  $L_z=\mathrm{RMSE}(Z_{\rm pred}-Z_{\rm ref})$", 16)

# ---------------- panel B ----------------
box(76, 6, 100, 112, PALE["B"])
text(80, 112, "B  どう解くか:ずれの影響を消してから比べる", 22, weight="bold")
arrow((73.5, 62), (76.5, 62), color=GREEN, lw=4)

# stage 1
box(79, 62, 94, 43, "white", ec=GREEN)
text(82, 100.5, "段階 1  lambda_z_dev", 19, GREEN, weight="bold")
text(82, 95.3, "元素ごとの平均を引く(偏差)", 15.5)
b1 = inset(84, 66, 42, 22)
bars(b1, dev(ref), dev(pred), (-1.1, 1.1))
b1.set_title(r"偏差 $\tilde{Z}$ では、ずれが消えて形だけが残る", fontsize=12.5, color=GREEN, pad=3)
text(130, 85, r"$\tilde Z_a=Z_a-\langle Z\rangle_{e(a)}$", 18)
text(130, 78.5, r"$L_{z\_dev}=\mathrm{RMSE}\!\left(\tilde Z_{\rm pred}-\tilde Z_{\rm ref}\right)$", 17)
text(130, 72.0, "参照・予測の両方から引く", 13, GRAY)
text(130, 67.5, "原子 1 個の元素は 0 を寄与", 13, GRAY)

# stage 2
box(79, 9, 94, 49, "white", ec=GREEN)
text(82, 53.5, "段階 2  lambda_dz", 19, GREEN, weight="bold")
text(82, 48.3, "複製ペア (+)/(−) の差を取る", 15.5)
for i, (lab, shift, col) in enumerate((("構造 (+)", 0.0, "#6b9bd1"), ("構造 (−)", 0.0, "#e7a66a"))):
    bx = 83 + i * 21
    box(bx, 25, 18, 20, "#f7f9fb", ec="#c9d2dc", lw=1.5, r=1.2)
    text(bx + 9, 42.3, lab, 12.5, ha="center")
    for j, (dx, dy) in enumerate(((4, 33), (10, 36), (14, 30), (8, 28.5))):
        ax.add_patch(Circle((bx + dx, dy), 1.7, fc=col, ec=INK, lw=1))
text(83, 21.5, "それぞれ全原子の平均を引き、", 12.5, GRAY)
text(83, 18.3, r"$\tilde Z=Z-\sum_a Z_a/N$  → 差を取る", 13.5)
text(83, 13.2, "共通のずれ δ は、差で打ち消される", 13, GREEN, weight="bold")
arrow((125, 35), (130, 35), color=INK, lw=3)
b2 = inset(140, 17, 29, 21)
ax2x = np.arange(4)
dz_ref = np.array([0.45, -0.30, 0.20, -0.35])
dz_pred = dz_ref + np.array([0.04, -0.05, 0.03, 0.04])
b2.bar(ax2x - 0.2, dz_ref, 0.38, color=BLUE); b2.bar(ax2x + 0.2, dz_pred, 0.38, color=ORANGE)
b2.axhline(0, color=INK, lw=1); b2.set_ylim(-0.7, 0.7); b2.set_xticks([])
b2.set_title(r"ペア差 $\Delta Z$", fontsize=12.5, color=GREEN, pad=2)
text(154, 44.6, r"$\Delta Z=[\tilde Z(+)-\tilde Z(-)]/2$", 15, ha="center")
text(154, 12.6, r"$L_{dz}=\mathrm{RMSE}(\Delta Z_{\rm pred}-\Delta Z_{\rm ref})$", 14, ha="center")

# ---------------- panel C ----------------
box(179, 6, 58, 112, PALE["C"])
text(183, 112, "C  学習への組み込み", 22, weight="bold")
arrow((176.5, 62), (179.5, 62), color=GREEN, lw=4)
text(183, 105.5, "全体の損失(足し合わせ)", 15.5, weight="bold")
text(183, 100.2, r"$L=L_E+L_F+L_V+\lambda_z L_z$", 15)
text(183, 95.0, r"$\;\;\;+\,\lambda_{z\_dev}L_{z\_dev}+\lambda_{dz}L_{dz}$", 15, color=GREEN)
text(183, 90.0, "既定は 0 = 無効。無ければ従来と同一", 13, GRAY)

box(182, 66, 52, 18, "white", lw=1.5, r=1.2)
text(184, 80.8, "nep.in の例", 13, weight="bold")
text(184, 76.0, "lambda_z_dev  1", 14.5, family="DejaVu Sans Mono")
text(184, 71.0, "lambda_dz     1", 14.5, family="DejaVu Sans Mono")

box(182, 43, 52, 20, "white", lw=1.5, r=1.2)
text(184, 59.6, "ペアの指定(コメント行)", 13, weight="bold")
text(184, 54.2, "bec_pair=<id>", 14, family="DejaVu Sans Mono")
text(184, 49.4, "bec_pair_sign=+ | -", 14, family="DejaVu Sans Mono")
text(184, 45.3, "id は一意。lambda_d と併用不可", 12, GRAY)

box(182, 26, 52, 14, "white", lw=1.5, r=1.2)
text(184, 36.4, "loss.out に列を追加", 13, weight="bold")
text(184, 31.2, "有効なときだけ: Zd- , dZ-", 13)
text(184, 28.0, "(Train / Test)", 12, GRAY)

box(182, 9, 52, 14, "#e8f5ee", ec=GREEN, lw=1.5, r=1.2)
text(184, 19.6, "状態:実装・テスト済み(bec_rev2)", 13, GREEN, weight="bold")
text(184, 14.8, "実データでの確認はこれから", 12.5)

text(W / 2, 2.6, "図の BEC 値は概念を示す模式値(実データではない)。式の RMSE は、実装の定義(構造ごとに原子数で割り、成分数 9 で平均、平方根)の略記。",
     12.5, GRAY, ha="center")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures", "fig_bec_dev_loss_concept.png")
fig.savefig(out, dpi=100)
print(out)
