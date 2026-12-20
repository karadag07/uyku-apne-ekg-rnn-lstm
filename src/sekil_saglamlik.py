"""Sunum için iki sağlamlık grafiği (300 dpi PNG) -> results/figures/

  saglamlik_auc_asamalar.png : 2 s, ROC-AUC; 3 seed, 10 seed ve 5-fold CV
  rr_2s_3s_cv_auc.png        : 5-fold CV ROC-AUC; RR üst sınırı 2 s (ana) ve 3 s (ek deney)

Kaynak: results/saglamlik/{seed10,cv}/rr{2,3}/runs.csv
std: 3/10 seed'de seed'ler arası; CV'de önce fold içinde seed ortalaması, sonra 5 fold arası.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S, FIG = ROOT / "results" / "saglamlik", ROOT / "results" / "figures"
runs = pd.concat([pd.read_csv(f) for f in sorted(S.glob("*/rr*/runs.csv"))], ignore_index=True)

COMBOS = [("v1", "rnn", "v1 RNN"), ("v1", "lstm", "v1 LSTM"), ("v2", "rnn", "v2 RNN"), ("v2", "lstm", "v2 LSTM")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def auc(cal, rr, v, cell, seeds=None):
    x = runs[(runs.calisma == cal) & (runs.rr == rr) & (runs.surum == v) & (runs.cell == cell)]
    if seeds is not None:
        x = x[x.seed.isin(seeds)]
    x = x.groupby("fold").roc_auc.mean() if cal == "cv" else x.roc_auc
    return x.mean(), x.std()


def chart(series, title, subtitle, fname):
    """series: [(ad, renk, [(ort, std) her kombinasyon için])]"""
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=300)
    k, n = len(series), len(COMBOS)
    h = 0.8 / k
    for i, (name, color, vals) in enumerate(series):
        y = np.arange(n) + (i - (k - 1) / 2) * h
        m = np.array([v[0] for v in vals])
        s = np.array([v[1] for v in vals])
        ax.barh(y, m, height=h * 0.88, color=color, label=name, zorder=2)
        ax.errorbar(m, y, xerr=s, fmt="none", ecolor=TEXT, elinewidth=0.9, capsize=2, alpha=0.6, zorder=3)
        for yy, mm, ss in zip(y, m, s):
            ax.text(min(mm + ss, 1.0) + 0.012, yy, f"{mm:.3f}", va="center", fontsize=7.5, color=TEXT)
    ax.axvline(0.5, color=MUTED, ls=(0, (3, 3)), lw=0.9, zorder=1)
    ax.text(0.505, n - 0.45, "0.5 = yazı tura", fontsize=7, color=MUTED, va="bottom")
    ax.set_yticks(np.arange(n), [c[2] for c in COMBOS], fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("ROC-AUC (ortalama ± std)", fontsize=8.5, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", color=TEXT, y=0.985)
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=MUTED, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=k, frameon=False, fontsize=8.5,
              handlelength=1.2, borderaxespad=0.3)
    fig.tight_layout()
    out = FIG / fname
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(out)


chart([("3 seed (tek bölme)", "#84b9f3", [auc("seed10", 2, v, c, seeds=[0, 1, 2]) for v, c, _ in COMBOS]),
       ("10 seed (tek bölme)", "#257de0", [auc("seed10", 2, v, c) for v, c, _ in COMBOS]),
       ("5-fold CV", "#0f4a96", [auc("cv", 2, v, c) for v, c, _ in COMBOS])],
      "Sağlamlık: ROC-AUC üç aşamada (RR üst sınırı 2 s)",
      "v1: normalizasyon eğitimden · v2: kayıt bazında normalizasyon · std: seed'ler arası (CV'de 5 fold arası)",
      "saglamlik_auc_asamalar.png")

chart([("2 s (ana)", "#257de0", [auc("cv", 2, v, c) for v, c, _ in COMBOS]),
       ("3 s (ek deney)", "#f47230", [auc("cv", 3, v, c) for v, c, _ in COMBOS])],
      "RR üst sınırı 2 s ve 3 s: 5-fold CV ROC-AUC",
      "35 kişi, her kişi bir kez testte · 3 seed · std: 5 fold arası",
      "rr_2s_3s_cv_auc.png")
