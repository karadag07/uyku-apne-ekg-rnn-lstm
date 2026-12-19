"""Deney sürümlerini karşılaştırır.

1) Normalizasyon: eğitimden vs kayıt bazında (RR + genlik)
2) Sürüm tablosu: ilk sürüm, kişi bazlı normalizasyon, sadece RR (iki normalizasyonla)

Kullanım:  python src/compare.py     (önce ilgili deneyler için evaluate.py çalışmış olmalı)
Çıktı   :  results/metrics/normalizasyon_karsilastirma.csv
           results/metrics/normalizasyon_kayit_bazinda.csv
           results/figures/normalizasyon_karsilastirma.png
           results/metrics/surum_karsilastirma.csv     (bulunan sürümler)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import C_MUTED, C_SURF, C_TEXT, COLORS, METRIC_TR, NAMES
from utils import exp_dirs, load_config

NORMS = {"train": "Eğitimden norm.", "kayit": "Kayıt bazında norm."}
SHOW = ["roc_auc", "accuracy", "sensitivity", "specificity", "f1"]
# (kısa ad, açıklama, normalizasyon, öznitelik)
VERSIONS = [
    ("v1_ilk", "İlk sürüm (RR+genlik, eğitimden norm.)", "train", "rr_amp"),
    ("v2_kisi_norm", "Kişi bazlı norm. (RR+genlik)", "kayit", "rr_amp"),
    ("v3_sadece_rr_kisi", "Sadece RR, kişi bazlı norm.", "kayit", "rr"),
    ("v3b_sadece_rr_egitim", "Sadece RR, eğitimden norm.", "train", "rr"),
]


def version_table(cfg):
    """Bulunan tüm sürümleri tek tabloda topla (eşik 0.5 ve Youden, 3 seed ort ± std)."""
    rows = []
    for key, desc, n, f in VERSIONS:
        fp = exp_dirs(cfg, n, f)["metrics"] / "per_seed.csv"
        if not fp.exists():
            print(f"[atlandı] {key}: {fp} yok")
            continue
        ps = pd.read_csv(fp)
        for cell in NAMES:
            for e in ["0.5", "youden"]:
                g = ps[(ps.cell == cell) & (ps.esik.astype(str) == e)]
                r = {"surum": key, "aciklama": desc, "normalizasyon": n, "oznitelik": f,
                     "model": NAMES[cell], "esik": e}
                for m in SHOW + ["precision"]:
                    r[m] = f"{g[m].mean():.3f} ± {g[m].std(ddof=1):.3f}"
                    r[f"{m}_ort"] = round(g[m].mean(), 4)
                rows.append(r)
    tab = pd.DataFrame(rows)
    out = exp_dirs(cfg, "train")["metrics"] / "surum_karsilastirma.csv"
    tab.to_csv(out, index=False)
    print("\n=== Sürüm karşılaştırması (test, eşik 0.5, ort ± std, 3 seed) ===")
    print(tab[tab.esik == "0.5"][["surum", "model"] + SHOW].to_string(index=False))
    print(f"Yazıldı: {out}")


def main():
    cfg = load_config()
    dirs = {n: exp_dirs(cfg, n) for n in NORMS}
    ps = pd.concat([pd.read_csv(dirs[n]["metrics"] / "per_seed.csv").assign(norm=n) for n in NORMS])
    ps = ps[ps.esik.astype(str) == "0.5"]

    rows = []
    for cell in NAMES:
        for n in NORMS:
            g = ps[(ps.cell == cell) & (ps.norm == n)]
            r = {"model": NAMES[cell], "normalizasyon": n}
            for m in SHOW + ["precision"]:
                r[m] = f"{g[m].mean():.3f} ± {g[m].std(ddof=1):.3f}"
            rows.append(r)
    tab = pd.DataFrame(rows)
    out = dirs["train"]["metrics"] / "normalizasyon_karsilastirma.csv"
    tab.to_csv(out, index=False)

    # Kayıt bazında doğruluk karşılaştırması
    pr = [pd.read_csv(dirs[n]["metrics"] / "per_record.csv").set_index("kayit") for n in NORMS]
    rec = pd.DataFrame({"apne_orani": pr[0]["apne_orani"]})
    for (n, d) in zip(NORMS, pr):
        for cell in NAMES:
            rec[f"{cell}_{n}"] = d[f"{cell}_dogruluk"]
    rec.round(3).to_csv(dirs["train"]["metrics"] / "normalizasyon_kayit_bazinda.csv")

    # Grafik: renk = model, taralı açık = eğitimden norm., dolu = kayıt bazında norm.
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(SHOW))
    w = 0.2
    k = 0
    for cell in NAMES:
        for n in NORMS:
            g = ps[(ps.cell == cell) & (ps.norm == n)][SHOW]
            m, s = g.mean().values, g.std(ddof=1).values
            xs = x + (k - 1.5) * w
            solid = n == "kayit"
            ax.bar(xs, m, w - 0.02, color=COLORS[cell] if solid else "white",
                   edgecolor=COLORS[cell], hatch=None if solid else "////", lw=1.2, zorder=2,
                   label=f"{NAMES[cell]} — {NORMS[n]}")
            ax.errorbar(xs, m, yerr=s, fmt="none", ecolor=C_TEXT, elinewidth=1, capsize=2.5, zorder=3)
            for xi, mi, si in zip(xs, m, s):
                ax.text(xi, mi + si + 0.012, f"{mi:.2f}", ha="center", va="bottom", fontsize=7, color=C_TEXT)
            k += 1
    ax.axhline(0.5, color=C_MUTED, ls=":", lw=1, zorder=1)
    ax.set_xticks(x, [METRIC_TR[m] for m in SHOW])
    ax.set(ylim=(0, 1.1), ylabel="Değer",
           title="Normalizasyon etkisi — test seti (eşik 0.5, ortalama ± std, 3 seed)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.savefig(dirs["train"]["figures"] / "normalizasyon_karsilastirma.png",
                dpi=cfg["results"]["dpi"], bbox_inches="tight", facecolor=C_SURF)

    pd.set_option("display.width", 200)
    print(tab.to_string(index=False))
    print("\nKayıt bazında doğruluk:")
    print(rec.round(3).to_string())
    print(f"\nYazıldı: {out}")
    version_table(cfg)


if __name__ == "__main__":
    main()
