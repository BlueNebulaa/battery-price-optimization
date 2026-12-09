"""Modul 5 — Grafik dan ekspor tabel untuk Bab II.

Standar: PNG 300 dpi ke output/figures/, judul + label sumbu bersatuan +
legenda, warna Bagian A biru dan Bagian B oranye di semua grafik.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from . import config

COLOR_A, COLOR_B = config.COLOR_A, config.COLOR_B
C_NORMAL, C_FAST, C_REP = "#00b894", "#f2a600", "#6a4ce2"   # komponen biaya (palet tervalidasi)
C_FASTPT = "#6a4ce2"                                         # titik fast charging
INK, INK_SOFT, GRID = "#222222", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110,
})


def _save(fig, name, fig_dir=config.FIG_DIR):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / name
    fig.savefig(path, dpi=config.DPI, bbox_inches="tight")
    return path


def fmt_rp(x, dec=2) -> str:
    """Format angka gaya Indonesia: 8.204,81."""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


# --------------------------------------------------------------------------
# 1. Profil kapasitas (wajib)
# --------------------------------------------------------------------------
def plot_capacity_profile(res_A, res_B, label_A="2A", label_B="2B", save=True):
    """C_t terhadap t untuk 2A dan 2B: penanda ▼ di siklus ganti, garis putus-putus
    di 70% dan 75%, titik fast charging diberi warna berbeda."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True, sharey=True)
    for ax, res, lab, col in ((axes[0], res_A, label_A, COLOR_A), (axes[1], res_B, label_B, COLOR_B)):
        s = res["schedule"]
        ax.plot(s["t"], s["C_raw"], color="#b5b5b5", lw=1.2, ls=(0, (1, 1.5)),
                label="Kapasitas tanpa intervensi $C^{raw}_t$")
        ax.plot(s["t"], s["C"], color=col, lw=2, label=f"$C_t$ Bagian {lab}")
        f = s[s["z"] == 1]
        ax.scatter(f["t"], f["C"], s=10, color=C_FASTPT, zorder=3, linewidths=0,
                   label=f"Fast charging (z=1), {res['n_fast']}×")
        for thr, ls in ((70, "--"), (75, "--")):
            active = thr == res["c_min"]
            ax.axhline(thr, color=INK if active else "#9a9a9a", lw=1.1 if active else 0.9, ls=ls)
            ax.text(1.0, thr, f" {thr}%" + (" (batas aktif)" if active else ""),
                    transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=8, color=INK if active else INK_SOFT)
        for k, t in enumerate(res["rep_cycles"], start=1):
            ax.scatter([t], [101.8], marker="v", s=70, color=INK, zorder=4,
                       label="Siklus ganti (y=1)" if k == 1 else None)
            ax.annotate(f"Ganti #{k}: t = {t}", (t, 101.8), xytext=(6, -1),
                        textcoords="offset points", fontsize=8.5, color=INK, va="center")
            ax.axvline(t, color=INK, lw=0.6, ls=":", alpha=0.6)
        ax.set_title(f"Bagian {lab}: $C_t \\geq {res['c_min']}$, $\\Sigma y \\leq {res['max_rep']}$  "
                     f"→  Z₂ = {fmt_rp(res['Z'])} ribu Rp", loc="left", fontsize=10)
        ax.set_ylabel("Kapasitas efektif (%)")
        ax.set_ylim(55, 104)
        ax.legend(loc="lower left", fontsize=8, ncol=2)
    axes[1].set_xlabel("Siklus t")
    axes[1].set_xlim(0, res_A["T"] + 1)
    fig.suptitle("Profil kapasitas baterai $C_t$ terhadap siklus (Data_1, Kelompok 4)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = _save(fig, "fig1_profil_kapasitas.png") if save else None
    return fig, path


# --------------------------------------------------------------------------
# 2. Heatmap penugasan
# --------------------------------------------------------------------------
def plot_assignment_heatmap(cost_A, cost_B, X_A, X_B, batteries, routes, penalized=None,
                            Z_A=None, Z_B=None, save=True):
    """Dua heatmap matriks biaya (1A, 1B) dengan sel terpilih dibingkai."""
    vmin, vmax = min(cost_A.min(), cost_B.min()), max(cost_A.max(), cost_B.max())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"wspace": 0.55})
    for ax, C, X, lab, col, Z in ((axes[0], cost_A, X_A, "1A (normal)", COLOR_A, Z_A),
                                  (axes[1], cost_B, X_B, "1B (Skenario 4)", COLOR_B, Z_B)):
        im = ax.imshow(C, cmap="Blues", vmin=vmin * 0.7, vmax=vmax)
        ax.grid(False)
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                frac = (C[i, j] - vmin * 0.7) / (vmax - vmin * 0.7)
                ax.text(j, i, fmt_rp(C[i, j], 2).rstrip("0").rstrip(","), ha="center", va="center",
                        fontsize=9, color="white" if frac > 0.6 else INK,
                        fontweight="bold" if X[i, j] else "normal")
                if X[i, j]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=col, lw=3))
        ylabels = list(batteries)
        if penalized is not None and lab.startswith("1B"):
            ylabels = [b + ("\n(×1,15)" if p else "") for b, p in zip(batteries, penalized)]
        ax.set_xticks(range(len(routes)), [r.replace("_", " ") for r in routes])
        ax.set_yticks(range(len(batteries)), ylabels)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        title = f"Bagian {lab}"
        if Z is not None:
            title += f": Z₁ = {fmt_rp(Z)}"
        ax.set_title(title, loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Biaya (ribu Rp)")
    cb.outline.set_visible(False)
    fig.suptitle("Matriks biaya penugasan; sel berbingkai = pasangan baterai–rute terpilih",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    path = _save(fig, "fig2_heatmap_penugasan.png") if save else None
    return fig, path


# --------------------------------------------------------------------------
# 3. Rincian biaya
# --------------------------------------------------------------------------
def plot_cost_breakdown(res_A, res_B, label_A="2A", label_B="2B", save=True):
    """Batang bertumpuk biaya normal, fast, dan ganti untuk 2A vs 2B."""
    comps = [("biaya_normal", "Normal charging", C_NORMAL),
             ("biaya_fast", "Fast charging", C_FAST),
             ("biaya_ganti", "Penggantian baterai", C_REP)]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.grid(axis="x", visible=False)
    x = np.arange(2)
    bottoms = np.zeros(2)
    for key, name, col in comps:
        vals = np.array([res_A["cost_breakdown"][key], res_B["cost_breakdown"][key]])
        ax.bar(x, vals, bottom=bottoms, width=0.5, color=col, edgecolor="white", linewidth=2,
               label=name)
        for xi, v, b in zip(x, vals, bottoms):
            if v > 0:
                ax.text(xi, b + v / 2, fmt_rp(v), ha="center", va="center", fontsize=8.5,
                        color="white" if col == C_REP else INK)
        bottoms += vals
    for xi, res, col in zip(x, (res_A, res_B), (COLOR_A, COLOR_B)):
        ax.text(xi, bottoms[xi] + 80, f"Z₂ = {fmt_rp(res['Z'])}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=INK)
    d = res_B["Z"] - res_A["Z"]
    ax.set_title(f"Rincian biaya siklus hidup: ΔZ₂ = Z₂ᴮ − Z₂ᴬ = {'+' if d >= 0 else ''}{fmt_rp(d)} ribu Rp",
                 loc="left")
    ax.set_xticks(x, [f"Bagian {label_A}\n(C≥{res_A['c_min']}, Σy≤{res_A['max_rep']})",
                      f"Bagian {label_B}\n(C≥{res_B['c_min']}, Σy≤{res_B['max_rep']})"])
    for tick, col in zip(ax.get_xticklabels(), (COLOR_A, COLOR_B)):
        tick.set_fontweight("bold")
    ax.set_ylabel("Biaya (ribu Rp)")
    ax.set_ylim(0, bottoms.max() * 1.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout()
    path = _save(fig, "fig3_rincian_biaya.png") if save else None
    return fig, path


# --------------------------------------------------------------------------
# 4. Pemakaian fast charging per segmen
# --------------------------------------------------------------------------
def plot_fast_usage(res_A, res_B, seg=20, label_A="2A", label_B="2B", save=True):
    """Jumlah fast charging per segmen `seg` siklus."""
    T = res_A["T"]
    edges = np.arange(0, T + seg, seg)
    labels = [f"{a + 1}–{min(a + seg, T)}" for a in edges[:-1]]
    def counts(res):
        s = res["schedule"]
        return np.histogram(s.loc[s["z"] == 1, "t"], bins=edges + 0.5)[0]
    cA, cB = counts(res_A), counts(res_B)
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.bar(x - w / 2 - 0.01, cA, w, color=COLOR_A, label=f"Bagian {label_A} (total {cA.sum()})")
    ax.bar(x + w / 2 + 0.01, cB, w, color=COLOR_B, label=f"Bagian {label_B} (total {cB.sum()})")
    for xi, a, b in zip(x, cA, cB):
        ax.text(xi - w / 2, a + 0.3, str(a), ha="center", fontsize=8, color=INK)
        ax.text(xi + w / 2, b + 0.3, str(b), ha="center", fontsize=8, color=INK)
    for res, col in ((res_A, COLOR_A), (res_B, COLOR_B)):
        for t in res["rep_cycles"]:
            pos = (t - 0.5) / seg - 0.5
            ax.axvline(pos, color=INK, lw=0.8, ls=":")
    if res_A["rep_cycles"]:
        t = res_A["rep_cycles"][0]
        ax.text((t - 0.5) / seg - 0.5, seg + 0.6, f" ganti t = {t}", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Segmen siklus t")
    ax.set_ylabel("Jumlah fast charging (siklus)")
    ax.set_ylim(0, seg + 2.5)
    ax.set_title(f"Sebaran fast charging per {seg} siklus (kuota total ⌊0,4T⌋ = {res_A['fast_quota']})",
                 loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    path = _save(fig, "fig4_fast_per_segmen.png") if save else None
    return fig, path


# --------------------------------------------------------------------------
# 5. Sensitivitas Z2 terhadap c_min
# --------------------------------------------------------------------------
def plot_sensitivity(sweep_df, res_A=None, res_B=None, save=True):
    """Z2 terhadap c_min untuk tiap max_rep; titik infeasible ditandai ×."""
    styles = {2: (COLOR_A, "o", "-"), 3: (COLOR_B, "s", "--"), 4: ("#00b894", "^", ":")}
    fig, ax = plt.subplots(figsize=(9, 5))
    ok = sweep_df[sweep_df["status"] == "Optimal"]
    ytop = ok["Z2"].max() * 1.03 if len(ok) else 1
    for mr, g in sweep_df.groupby("max_rep"):
        col, mk, ls = styles.get(mr, ("#888888", "d", "-"))
        go = g[g["status"] == "Optimal"]
        ax.plot(go["c_min"], go["Z2"], color=col, marker=mk, ms=7 if mr != 2 else 8,
                lw=2, ls=ls, mfc="white" if mr == 3 else col, mew=1.6,
                label=f"Σy ≤ {mr}")
        gi = g[g["status"] != "Optimal"]
        if len(gi):
            ax.scatter(gi["c_min"], [ytop] * len(gi), marker="x", s=60, color=col,
                       label=f"Σy ≤ {mr}: infeasible")
    for res, lab, dx, dy, ha in ((res_A, "2A", 4, 60, "left"), (res_B, "2B", -6, 130, "right")):
        if res is not None:
            ax.annotate(f"{lab} (c_min={res['c_min']}, Σy≤{res['max_rep']}): Z₂ = {fmt_rp(res['Z'])}",
                        (res["c_min"], res["Z"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, fontsize=8.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=0.8))
    piv = ok.pivot(index="c_min", columns="max_rep", values="Z2")
    if piv.shape[1] > 1 and np.allclose(piv.to_numpy(), piv.iloc[:, [0]].to_numpy(), atol=1e-4):
        ax.text(0.02, 0.62, "Kurva berimpit: menaikkan kuota ganti\n"
                "tidak menurunkan Z₂ pada rentang c_min ini.",
                transform=ax.transAxes, fontsize=8.5, color=INK_SOFT, va="top")
    ax.set_xlabel("Ambang batas aman c_min (%)")
    ax.set_ylabel("Biaya minimum Z₂ (ribu Rp)")
    ax.set_xticks(sorted(sweep_df["c_min"].unique()))
    ax.set_title("Sensitivitas Z₂ terhadap ambang batas aman dan kuota penggantian", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = _save(fig, "fig5_sensitivitas_cmin.png") if save else None
    return fig, path


def plot_penalty_sweep(sweep_pen_df, save=True):
    """Z1B terhadap faktor penalti (sweep_penalty_1B)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(sweep_pen_df["faktor"], sweep_pen_df["Z1B"], color=COLOR_B, marker="o", ms=7, lw=2,
            label="Z₁ᴮ (biaya minimum dengan penalti)")
    ax.axhline(sweep_pen_df["Z1B"].iloc[0], color=COLOR_A, lw=1.2, ls="--", label="Z₁ᴬ (tanpa penalti)")
    for _, r in sweep_pen_df.iterrows():
        ax.annotate(fmt_rp(r["Z1B"]), (r["faktor"], r["Z1B"]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    ax.set_xlabel("Faktor penalti biaya baterai di atas median")
    ax.set_ylabel("Biaya (ribu Rp)")
    ax.set_title("Sensitivitas Z₁ᴮ terhadap besar penalti degradasi", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = _save(fig, "fig6_sensitivitas_penalti_1B.png") if save else None
    return fig, path


# --------------------------------------------------------------------------
# 6. Ekspor tabel (wajib)
# --------------------------------------------------------------------------
def export_tables(results: dict, path=config.TABLE_DIR, xlsx_name="hasil_kel4.xlsx") -> list:
    """Tulis setiap DataFrame ke output/tables/<nama>.csv dan satu file Excel (satu sheet per tabel)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in results.items():
        p = path / f"{name}.csv"
        df.to_csv(p, index=df.index.name is not None, encoding="utf-8-sig")
        written.append(p)
    xlsx = path / xlsx_name
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        for name, df in results.items():
            df.to_excel(w, sheet_name=name[:31], index=df.index.name is not None)
    written.append(xlsx)
    return written
