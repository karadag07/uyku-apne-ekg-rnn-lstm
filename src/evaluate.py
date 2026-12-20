"""Test seti değerlendirmesi: metrikler (eşik 0.5 + Youden J), grafikler.

Kullanım:  python src/evaluate.py
Girdi : results/models/<cell>_s<seed>.keras, results/metrics/history_*.csv, split.json
Çıktı : results/metrics/{per_seed,summary,per_record}.csv, results/figures/*.png
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from tensorflow import keras

from dataset import load_splits
from models import CELLS
from utils import FEATURES, exp_dirs, load_config, path

NAMES = {"rnn": "RNN", "lstm": "LSTM"}
COLORS = {"rnn": "#257de0", "lstm": "#f47230"}          # kategorik slot 1, 2
C_TEXT, C_MUTED, C_GRID, C_SURF = "#191919", "#666666", "#e5e5e5", "#ffffff"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#f5f9ff", "#cce3fd", "#84b9f3",
                                                         "#338ced", "#1b64be", "#0e3d7e"])
DIRS: dict = {}  # main() doldurur: metrics / figures / models
NORM_TR = {"train": "eğitimden normalizasyon", "kayit": "kayıt bazında normalizasyon"}
METRICS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc"]
METRIC_TR = {"accuracy": "Doğruluk", "sensitivity": "Duyarlılık", "specificity": "Özgüllük",
             "precision": "Kesinlik", "f1": "F1", "roc_auc": "ROC-AUC"}

plt.rcParams.update({
    "axes.edgecolor": C_MUTED, "axes.labelcolor": C_TEXT, "xtick.color": C_MUTED,
    "ytick.color": C_MUTED, "axes.grid": True, "grid.color": C_GRID, "axes.titlecolor": C_TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})


def sfx():
    """Ek deneylerde başlığa normalizasyon türünü ekler; ana deneyde boş."""
    n, f = DIRS.get("norm", "train"), DIRS.get("feat", "rr_amp")
    parts = ([NORM_TR[n]] if n != "train" else []) + (["sadece RR"] if f == "rr" else [])
    return f"\n({', '.join(parts)})" if parts else ""


def metrics_at(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    return {
        "accuracy": (tp + tn) / len(y), "sensitivity": sens,
        "specificity": tn / (tn + fp) if tn + fp else np.nan, "precision": prec,
        "f1": 2 * prec * sens / (prec + sens) if prec + sens else np.nan,
        "roc_auc": roc_auc_score(y, p), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def predict_all(cfg, data):
    """Her model x seed için val/test olasılıkları (önbelleğe alınır)."""
    mdir, mtr = DIRS["models"], DIRS["metrics"]
    preds = {}
    for cell in CELLS:
        for s in cfg["seeds"]:
            tag = f"{cell}_s{s}"
            cache = mtr / f"preds_{tag}.npz"
            mfile = mdir / f"{tag}.keras"
            # Önbellek yalnızca modelden yeniyse geçerli (model yeniden eğitildiyse tahmin yeniden)
            if cache.exists() and (not mfile.exists()
                                   or cache.stat().st_mtime > mfile.stat().st_mtime):
                d = np.load(cache)
                preds[tag] = {"val": d["val"], "test": d["test"]}
                continue
            model = keras.models.load_model(mfile)
            pv = model.predict(data["val"]["X"], batch_size=512, verbose=0).ravel()
            pt = model.predict(data["test"]["X"], batch_size=512, verbose=0).ravel()
            np.savez_compressed(cache, val=pv, test=pt)
            preds[tag] = {"val": pv, "test": pt}
            print(f"tahmin: {tag}")
    return preds


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"


def save(fig, cfg, name):
    fig.savefig(DIRS["figures"] / name, dpi=cfg["results"]["dpi"],
                bbox_inches="tight", facecolor=C_SURF)
    plt.close(fig)
    print(f"grafik: {name}")


# ----------------------------------------------------------------- grafikler
def plot_roc(cfg, yt, preds, per_seed):
    fig, ax = plt.subplots(figsize=(6, 5.6))
    grid = np.linspace(0, 1, 501)
    for cell in CELLS:
        tprs = []
        for s in cfg["seeds"]:
            fpr, tpr, _ = roc_curve(yt, preds[f"{cell}_s{s}"]["test"])
            ax.plot(fpr, tpr, color=COLORS[cell], lw=0.8, alpha=0.35)
            tprs.append(np.interp(grid, fpr, tpr))
        auc = per_seed[(per_seed.cell == cell) & (per_seed.esik == "0.5")]["roc_auc"]
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0] = 0
        ax.plot(grid, mean_tpr, color=COLORS[cell], lw=2,
                label=f"{NAMES[cell]}  AUC = {auc.mean():.3f} ± {auc.std(ddof=1):.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color=C_MUTED, lw=1, label="Rastgele tahmin (AUC = 0.5)")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Yanlış pozitif oranı (1 − özgüllük)",
           ylabel="Doğru pozitif oranı (duyarlılık)",
           title=f"ROC eğrisi — test seti (7 kayıt){sfx()}\nkalın: 3 seed ortalaması, ince: tek seed")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=False)
    save(fig, cfg, "roc_karsilastirma.png")


def plot_confusion(cfg, cell, cm):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(row_pct, cmap=BLUES, vmin=0, vmax=1)
    labels = ["Normal (N)", "Apne (A)"]
    for i in range(2):
        for j in range(2):
            dark = row_pct[i, j] > 0.55
            ax.text(j, i, f"{cm[i, j]:,}\n%{100 * row_pct[i, j]:.1f}".replace(",", "."),
                    ha="center", va="center", fontsize=13, color="white" if dark else C_TEXT)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set(xlabel="Tahmin", ylabel="Gerçek")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_seed = len(cfg["seeds"])
    ax.set_title(f"Karmaşıklık matrisi — {NAMES[cell]}{sfx()}\n"
                 f"test seti, eşik 0.5, {n_seed} seed toplamı (yüzde: satır bazında)")
    save(fig, cfg, f"confusion_{cell}.png")


def plot_loss(cfg, cell, ymax):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    mdir = DIRS["metrics"]
    for k, s in enumerate(cfg["seeds"]):
        h = pd.read_csv(mdir / f"history_{cell}_s{s}.csv", index_col="epoch")
        ax.plot(h.index, h["loss"], color=COLORS["rnn"], lw=1.6, alpha=0.9,
                label="Eğitim kaybı" if k == 0 else None)
        ax.plot(h.index, h["val_loss"], color=COLORS["lstm"], lw=1.6, alpha=0.9,
                label="Doğrulama kaybı" if k == 0 else None)
        b = h["val_loss"].idxmin()
        ax.plot(b, h.loc[b, "val_loss"], "o", ms=7, color=COLORS["lstm"], mec="white", mew=1.2,
                label="En iyi epoch (geri yüklenen)" if k == 0 else None)
    ax.set(xlabel="Epoch", ylabel="İkili çapraz entropi kaybı", ylim=(None, ymax),
           title=f"Eğitim / doğrulama kaybı — {NAMES[cell]} ({len(cfg['seeds'])} seed){sfx()}")
    ax.legend(frameon=False, loc="upper right")
    save(fig, cfg, f"loss_{cell}.png")


def plot_bars(cfg, per_seed):
    d = per_seed[per_seed.esik == "0.5"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(METRICS))
    w = 0.38
    for k, cell in enumerate(CELLS):
        g = d[d.cell == cell][METRICS]
        m, s = g.mean().values, g.std(ddof=1).values
        xs = x + (k - 0.5) * w
        ax.bar(xs, m, w - 0.02, color=COLORS[cell], label=NAMES[cell], zorder=2)
        ax.errorbar(xs, m, yerr=s, fmt="none", ecolor=C_TEXT, elinewidth=1, capsize=3, zorder=3)
        for xi, mi, si in zip(xs, m, s):
            ax.text(xi, mi + si + 0.015, f"{mi:.2f}", ha="center", va="bottom", fontsize=8, color=C_TEXT)
    ax.set_xticks(x, [METRIC_TR[m] for m in METRICS])
    ax.set(ylim=(0, 1.08), ylabel="Değer",
           title=f"Test metrikleri — RNN ve LSTM (eşik 0.5, ortalama ± std, 3 seed){sfx()}")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, cfg, "metrik_bar.png")


def plot_night(cfg, data, preds, rec):
    t = data["test"]
    sel = t["record"] == rec
    minutes, y = t["minute_idx"][sel], t["y"][sel]
    p = np.mean([preds[f"lstm_s{s}"]["test"][sel] for s in cfg["seeds"]], axis=0)
    hrs = minutes / 60
    fig, ax = plt.subplots(figsize=(12, 3.8))
    # Gerçek apne dakikalarını gölgele
    for m, lab in zip(minutes, y):
        if lab:
            ax.axvspan(m / 60, (m + 1) / 60, color=COLORS["lstm"], alpha=0.22, lw=0)
    ax.plot(hrs, p, color=COLORS["rnn"], lw=1.3)
    ax.axhline(0.5, color=C_MUTED, ls="--", lw=1)
    acc = ((p >= 0.5) == y).mean()
    ax.set(ylim=(-0.02, 1.02), xlim=(hrs.min(), hrs.max() + 1 / 60),
           xlabel="Kayıt başından itibaren süre (saat)", ylabel="LSTM apne olasılığı",
           title=f"Gece zaman çizelgesi — test kaydı {rec} (apne oranı %{100 * y.mean():.0f}, "
                 f"dakika doğruluğu %{100 * acc:.1f}, 3 seed ortalaması){sfx()}")
    from matplotlib.patches import Patch
    ax.legend(handles=[plt.Line2D([], [], color=COLORS["rnn"], lw=1.5, label="LSTM olasılığı"),
                       Patch(color=COLORS["lstm"], alpha=0.35, label="Gerçek apne dakikası"),
                       plt.Line2D([], [], color=C_MUTED, ls="--", label="Eşik 0.5")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    save(fig, cfg, "gece_zaman_cizelgesi.png")


# ----------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", choices=["train", "kayit"], help="config'teki normalization'ı ezer")
    ap.add_argument("--feat", choices=list(FEATURES), help="config'teki features'ı ezer")
    cfg = load_config()
    a = ap.parse_args()
    norm = a.norm or cfg.get("normalization", "train")
    feat = a.feat or cfg.get("features", "rr_amp")
    DIRS.update(exp_dirs(cfg, norm, feat), norm=norm, feat=feat)
    print(f"Normalizasyon: {norm} | öznitelik: {feat} | çıktılar: {DIRS['metrics'].parent}")
    data = load_splits(cfg, norm, feat)
    yv, yt = data["val"]["y"].astype(int), data["test"]["y"].astype(int)
    preds = predict_all(cfg, data)

    rows = []
    for cell in CELLS:
        for s in cfg["seeds"]:
            pr = preds[f"{cell}_s{s}"]
            thr = youden_threshold(yv, pr["val"])
            for name, th in [("0.5", 0.5), ("youden", thr)]:
                rows.append({"cell": cell, "seed": s, "esik": name, "esik_degeri": th,
                             **metrics_at(yt, pr["test"], th)})
    per_seed = pd.DataFrame(rows)
    mdir = DIRS["metrics"]
    per_seed.to_csv(mdir / "per_seed.csv", index=False)

    # summary: satır = model x metrik, sütunlar = eşik 0.5 ve Youden (ort, std, metin)
    srows = []
    for cell in CELLS:
        for m in METRICS + ["esik_degeri"]:
            r = {"model": NAMES[cell], "metrik": m}
            for e in ["0.5", "youden"]:
                v = per_seed[(per_seed.cell == cell) & (per_seed.esik == e)][m]
                r[f"esik_{e}_ort"], r[f"esik_{e}_std"] = v.mean(), v.std(ddof=1)
                r[f"esik_{e}"] = fmt(v.mean(), v.std(ddof=1))
            srows.append(r)
    summary = pd.DataFrame(srows)
    summary.to_csv(mdir / "summary.csv", index=False)

    # Kayıt bazında test doğruluğu (seed ortalaması olasılıkla)
    prow = []
    for rec in sorted(set(data["test"]["record"])):
        sel = data["test"]["record"] == rec
        r = {"kayit": rec, "dakika": int(sel.sum()), "apne_orani": float(yt[sel].mean())}
        for cell in CELLS:
            p = np.mean([preds[f"{cell}_s{s}"]["test"][sel] for s in cfg["seeds"]], axis=0)
            r[f"{cell}_dogruluk"] = float(((p >= 0.5) == yt[sel]).mean())
            r[f"{cell}_tahmin_apne_orani"] = float((p >= 0.5).mean())
        prow.append(r)
    per_record = pd.DataFrame(prow)
    per_record.to_csv(mdir / "per_record.csv", index=False)

    # Grafikler
    plot_roc(cfg, yt, preds, per_seed)
    for cell in CELLS:
        cm = per_seed[(per_seed.cell == cell) & (per_seed.esik == "0.5")][["tn", "fp", "fn", "tp"]].sum()
        plot_confusion(cfg, cell, np.array([[cm.tn, cm.fp], [cm.fn, cm.tp]]))
    ymax = max(pd.read_csv(mdir / f"history_{c}_s{s}.csv")[["loss", "val_loss"]].max().max()
               for c in CELLS for s in cfg["seeds"]) * 1.05
    for cell in CELLS:
        plot_loss(cfg, cell, ymax)
    plot_bars(cfg, per_seed)
    # Gece çizelgesi: apne oranı %50'ye en yakın test kaydı (iki sınıf da görünsün)
    rec = per_record.iloc[(per_record.apne_orani - 0.5).abs().argmin()]["kayit"]
    plot_night(cfg, data, preds, rec)

    pd.set_option("display.width", 200)
    print("\n=== ÖZET (test, ortalama ± std, 3 seed) ===")
    print(summary[["model", "metrik", "esik_0.5", "esik_youden"]].to_string(index=False))
    print("\n=== Kayıt bazında (seed ortalaması, eşik 0.5) ===")
    print(per_record.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
