"""RR üst sınırı raporu: 2 s (ana sonuç) ve 3 s (ek deney); 3 seed, 10 seed ve 5-fold CV.

Çalıştırma:  python src/rapor_html.py   ->  results/rr_esik_karsilastirma.html

Tüm sayılar dosyalardan hesaplanır:
  2 s, 3 seed : results/{metrics,kayit_norm,...}            (ana sonuçlar)
  3 s, 3 seed : results/ek_deney_rr3/...                    (ek deney)
  10 seed, CV : results/saglamlik/{seed10,cv}/rr{2,3}/runs.csv + preds/*.npz
  etiketler   : data/processed_rr{2,3}/  (havuz AUC ve kayıt bazında sonuçlar için)
"""
import copy
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import _load_records  # noqa: E402
from utils import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R, E, S = ROOT / "results", ROOT / "results" / "ek_deney_rr3", ROOT / "results" / "saglamlik"
OUT = R / "rr_esik_karsilastirma.html"

VERS = [  # 3 seed'lik ilk karşılaştırmadaki dört deney
    ("v1_ilk", "v1 · Ana deney", "RR + R-genliği, normalizasyon eğitimden", "metrics"),
    ("v2_kisi_norm", "v2 · Kişi bazlı norm.", "RR + R-genliği, her kayıt kendi istatistiğiyle", "kayit_norm/metrics"),
    ("v3_sadece_rr_kisi", "v3 · Sadece RR, kişi bazlı", "Yalnız RR, her kayıt kendi istatistiğiyle", "kayit_norm_sadece_rr/metrics"),
    ("v3b_sadece_rr_egitim", "v3b · Sadece RR, eğitimden", "Yalnız RR, normalizasyon eğitimden", "train_norm_sadece_rr/metrics"),
]
SV = {"v1": "v1 · Ana deney (normalizasyon eğitimden)", "v2": "v2 · Kişi bazlı normalizasyon"}
CELLS = [("rnn", "RNN"), ("lstm", "LSTM")]
METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("sensitivity", "Recall"),
           ("specificity", "Specificity"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]
ESIK = {"05": "Eşik 0.5", "youden": "Youden eşiği (doğrulama setinden)"}


def esc(s):
    return html.escape(str(s))


def col(k, e):
    return "roc_auc" if k == "roc_auc" else f"{k}_{e}"


def ms(m, s, d=3):
    return f"{m:.{d}f} <small>± {s:.{d}f}</small>"


def pfmt(p):
    if pd.isna(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def delta(x, d=3):
    if abs(x) < 0.5 * 10 ** -d:
        return f'<span class="d">= {0:.{d}f}</span>'
    return f'<span class="d {"up" if x > 0 else "dn"}">{"▲" if x > 0 else "▼"} {x:+.{d}f}</span>'


def holm(ps):
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(np.argsort(ps)):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def wil(d):
    d = np.asarray(d, float)
    return np.nan if np.allclose(d, 0) else float(wilcoxon(d).pvalue)


# ======================================================================= veri
cfg = load_config()
folds = json.loads((S / "cv" / "folds.json").read_text(encoding="utf-8"))
base_split = json.loads((R / "metrics" / "split.json").read_text(encoding="utf-8"))["records"]

runs_raw = pd.concat([pd.read_csv(f) for f in sorted(S.glob("*/rr*/runs.csv"))], ignore_index=True)
runs = runs_raw.copy()
# F1 istisnası: TP = 0 iken precision = recall = 0 olur ve 2PR/(P+R) 0/0 verir (kayıtta NaN).
# Tanım F1 = 2TP / (2TP + FP + FN) ile bu durumda F1 = 0'dır; raporda 0 kullanılır.
f1_fix = []
for e in ESIK:
    m = runs[f"f1_{e}"].isna() & (runs[f"sensitivity_{e}"] == 0) & (runs[f"precision_{e}"] == 0)
    f1_fix += [(i, e) for i in runs.index[m]]
    runs.loc[m, f"f1_{e}"] = 0.0
mcols = [c for c in runs if c.split("_")[0] in {"roc", "accuracy", "sensitivity", "specificity", "precision", "f1"}]
assert runs[mcols].notna().all().all(), "beklenmeyen NaN metrik"


def sel(cal, rr=None, v=None, cell=None, df=None):
    d = runs if df is None else df
    m = d.calisma == cal
    if rr is not None:
        m &= d.rr == rr
    if v is not None:
        m &= d.surum == v
    if cell is not None:
        m &= d.cell == cell
    return d[m]


def agg(cal, rr, v, cell, k, e="05", seeds=None, df=None):
    """seed10: seed'ler arası ort ± std. cv: önce fold içinde seed ortalaması, sonra 5 fold'un ort ± std'si."""
    x = sel(cal, rr, v, cell, df)
    if seeds is not None:
        x = x[x.seed.isin(seeds)]
    x = x.groupby("fold")[col(k, e)].mean() if cal == "cv" else x[col(k, e)]
    return float(x.mean()), float(x.std()), len(x)


# 3 seed'lik ilk sonuçlar seed10'daki seed 0-2 ile aynı tahminlerden gelir: tutarlılık kontrolü
for rr, src in ((2, R), (3, E)):
    sk = pd.read_csv(src / "metrics" / "surum_karsilastirma.csv")
    sk["esik"] = sk["esik"].astype(str)
    for v, key in (("v1", "v1_ilk"), ("v2", "v2_kisi_norm")):
        for cell, lab in CELLS:
            r = sk[(sk.surum == key) & (sk.model == lab) & (sk.esik == "0.5")].iloc[0]
            got = agg("seed10", rr, v, cell, "roc_auc", seeds=[0, 1, 2])[0]
            assert abs(got - r.roc_auc_ort) < 1e-3, (rr, v, cell, got, r.roc_auc_ort)

# Havuz AUC ve kayıt bazında sonuçlar (CV: her kayıt tam bir kez testte)
lab = {}
for rr in (2, 3):
    c = copy.deepcopy(cfg)
    c["data"]["processed_dir"] = f"data/processed_rr{rr}"
    for f, sp in enumerate(folds):
        _, y, rec, _ = _load_records(c, sp["test"])
        lab[(rr, f)] = (y.astype(int), rec)

pooled, per_rec = [], []
for rr in (2, 3):
    for v in SV:
        for cell, _ in CELLS:
            for s in sorted(sel("cv").seed.unique()):
                Y, P, RC = [], [], []
                for f in range(len(folds)):
                    p = np.load(S / "cv" / f"rr{rr}" / v / f"fold{f}" / "preds" / f"{cell}_s{s}.npz")["test"]
                    y, rec = lab[(rr, f)]
                    assert len(p) == len(y)
                    Y.append(y), P.append(p), RC.append(rec)
                Y, P, RC = map(np.concatenate, (Y, P, RC))
                pooled.append({"rr": rr, "surum": v, "cell": cell, "seed": s, "auc": roc_auc_score(Y, P)})
                for r in np.unique(RC):
                    mm = RC == r
                    per_rec.append({"rr": rr, "surum": v, "cell": cell, "seed": s, "kayit": r,
                                    "gercek": Y[mm].mean(), "tahmin": (P[mm] >= .5).mean(),
                                    "dogruluk": ((P[mm] >= .5) == Y[mm]).mean(), "n": int(mm.sum())})
pooled = pd.DataFrame(pooled)
per_rec = pd.DataFrame(per_rec).groupby(["rr", "surum", "cell", "kayit"]).mean(numeric_only=True).reset_index()


def pool(rr, v, cell):
    x = pooled[(pooled.rr == rr) & (pooled.surum == v) & (pooled.cell == cell)].auc
    return float(x.mean()), float(x.std())


# ======================================================================= testler
def pairs(cal, by, k="roc_auc", e="05", **fix):
    """Eşleştirilmiş farklar. by='rr' -> 3 s − 2 s, by='cell' -> LSTM − RNN."""
    d = sel(cal, **fix)
    idx = ["fold", "seed"] if cal == "cv" else ["seed"]
    pv = d.pivot_table(index=idx, columns=by, values=col(k, e))
    return (pv[3] - pv[2]) if by == "rr" else (pv["lstm"] - pv["rnn"])


lr_rows = []  # LSTM − RNN (AUC)
for cal in ("seed10", "cv"):
    for v in SV:
        for rr in (2, 3):
            dd = pairs(cal, "cell", v=v, rr=rr)
            row = {"cal": cal, "v": v, "rr": rr, "fark": dd.mean(), "kazanc": int((dd > 0).sum()), "n": len(dd), "p": wil(dd)}
            if cal == "cv":
                fw = sel("cv", rr, v).pivot_table(index="fold", columns="cell", values="roc_auc")
                row["fold_kazanc"] = int((fw.lstm > fw.rnn).sum())
            lr_rows.append(row)
lr = pd.DataFrame(lr_rows)
lr["p_holm"] = holm(lr.p)

rr_rows = []  # 3 s − 2 s, tüm metrikler
for cal in ("seed10", "cv"):
    for v in SV:
        for cell, _ in CELLS:
            for k, _ in METRICS:
                dd = pairs(cal, "rr", k=k, v=v, cell=cell)
                rr_rows.append({"cal": cal, "v": v, "cell": cell, "k": k, "fark": dd.mean(), "n": len(dd),
                                "artan": int((dd > 0).sum()), "p": wil(dd)})
rrt = pd.DataFrame(rr_rows)
auc_mask = rrt.k == "roc_auc"
rrt.loc[auc_mask, "p_holm"] = holm(rrt.loc[auc_mask, "p"])
n_rr_tests = int(rrt.p.notna().sum())
n_rr_sig = int((rrt.p < 0.05).sum())

# Başarısız eğitim(ler): F1 istisnası olan satırlar
fail_rows = ""
for i, e in f1_fix:
    r = runs.loc[i]
    d = S / r.calisma / f"rr{int(r.rr)}" / r.surum
    d = d / f"fold{int(r.fold)}" if r.calisma == "cv" else d
    p = np.load(d / "preds" / f"{r.cell}_s{int(r.seed)}.npz")["test"]
    y = lab[(int(r.rr), int(r.fold))][0] if r.calisma == "cv" else None
    thr = 0.5 if e == "05" else r.youden_esik
    if y is not None:
        yh = p >= thr
        tp, fp, fn = int((yh & (y == 1)).sum()), int((yh & (y == 0)).sum()), int((~yh & (y == 1)).sum())
    else:
        tp = fp = fn = "?"
    f1_drop = agg(r.calisma, int(r.rr), r.surum, r.cell, "f1", e, df=runs_raw)[0]
    f1_zero = agg(r.calisma, int(r.rr), r.surum, r.cell, "f1", e)[0]
    fail_rows += (f"<tr><td>{r.calisma} · {int(r.rr)} s · {r.surum} · {r.cell.upper()} · fold {int(r.fold)} · seed {int(r.seed)}</td>"
                  f"<td class=n>{r.roc_auc:.3f}</td><td class=n>{ESIK[e]}</td><td class=n>{tp} / {fp} / {fn}</td>"
                  f"<td class=n>{f1_zero:.3f}</td><td class=n>{f1_drop:.3f}</td></tr>")
fail = runs.loc[[i for i, _ in f1_fix]]

# Kararsız (çöken) eğitimler: v2 LSTM'de AUC < 0.65
weak = runs[(runs.surum == "v2") & (runs.cell == "lstm") & (runs.roc_auc < 0.65)].sort_values(["calisma", "rr", "roc_auc"])

# ======================================================================= grafik
def bar_chart(rows, series, title, lo=0.0, hi=1.0, ref=None):
    """rows: [(etiket, [(ort, std), ...])], series: [(css sınıfı, ad)]"""
    W, left, right, top = 760, 92, 24, 34
    bh, gap, grp = 10, 3, 14
    k = len(series)
    H = top + len(rows) * (k * bh + (k - 1) * gap + grp) + 30
    pw = W - left - right
    X = lambda v: left + (v - lo) / (hi - lo) * pw  # noqa: E731
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}" class="chart">']
    for t in np.linspace(lo, hi, 6):
        s.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top-6}" y2="{H-24}" class="grid"/>')
        s.append(f'<text x="{X(t):.1f}" y="{H-8}" class="ax" text-anchor="middle">{t:.1f}</text>')
    if ref is not None:
        s.append(f'<line x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="{top-6}" y2="{H-24}" class="ref"/>')
        s.append(f'<text x="{X(ref)+4:.1f}" y="{top-10}" class="ax">{ref} = yazı tura</text>')
    y = top
    for labl, vals in rows:
        s.append(f'<text x="{left-8}" y="{y + (k*bh + (k-1)*gap)/2 + 4:.1f}" class="lab" text-anchor="end">{esc(labl)}</text>')
        for i, ((v, sd), (cls, nm)) in enumerate(zip(vals, series)):
            yy = y + i * (bh + gap)
            w = max(X(v) - left, 5)
            tip = f"{labl} · {nm}: {v:.3f} ± {sd:.3f}"
            s.append(f'<g class="bar"><title>{esc(tip)}</title>'
                     f'<rect x="{left-2}" y="{yy-1}" width="{pw+4}" height="{bh+2}" class="hit"/>'
                     f'<path d="M{left},{yy} h{w-4:.1f} a4,4 0 0 1 4,4 v{bh-8} a4,4 0 0 1 -4,4 h{-(w-4):.1f} z" class="{cls}"/>'
                     f'<line x1="{X(max(lo, v-sd)):.1f}" x2="{X(min(hi, v+sd)):.1f}" y1="{yy+bh/2}" y2="{yy+bh/2}" class="err"/>'
                     f'<text x="{X(min(hi, v+sd))+5:.1f}" y="{yy+bh-1.5}" class="val">{v:.3f}</text></g>')
        y += k * bh + (k - 1) * gap + grp
    s.append("</svg>")
    return "".join(s)


def legend(series):
    return '<div class="legend">' + "".join(f'<span><i class="{c}"></i>{esc(n)}</span>' for c, n in series) + "</div>"


COMBOS = [(v, c, f"{v} {cl}") for v in SV for c, cl in CELLS]
ST = [("t1", "3 seed (tek bölme)"), ("t2", "10 seed (tek bölme)"), ("t3", "5-fold CV")]
stage_rows = [(lb, [agg("seed10", 2, v, c, "roc_auc", seeds=[0, 1, 2])[:2], agg("seed10", 2, v, c, "roc_auc")[:2],
                    agg("cv", 2, v, c, "roc_auc")[:2]]) for v, c, lb in COMBOS]
RS = [("s1", "2 s (ana)"), ("s2", "3 s (ek deney)")]
cv_rr_rows = [(lb, [agg("cv", 2, v, c, "roc_auc")[:2], agg("cv", 3, v, c, "roc_auc")[:2]]) for v, c, lb in COMBOS]
s10_rr_rows = [(lb, [agg("seed10", 2, v, c, "roc_auc")[:2], agg("seed10", 3, v, c, "roc_auc")[:2]]) for v, c, lb in COMBOS]


# ======================================================================= tablolar
def main_table(cal, rr, e="05"):
    body = ""
    for v in SV:
        body += f'<tr class="grp"><td colspan="{len(METRICS) + 2 + (cal == "cv")}">{esc(SV[v])}</td></tr>'
        for c, cl in CELLS:
            cells = "".join(f"<td class=n>{ms(*agg(cal, rr, v, c, k, e)[:2])}</td>"
                            for k, _ in METRICS if not (e == "youden" and k == "roc_auc"))
            if cal == "cv" and e == "05":
                cells += f"<td class=n>{ms(*pool(rr, v, c))}</td>"
            body += f"<tr><td>{cl}</td>{cells}</tr>"
    heads = "".join(f"<th class=n>{l}</th>" for k, l in METRICS if not (e == "youden" and k == "roc_auc"))
    if cal == "cv" and e == "05":
        heads += "<th class=n>Havuz AUC</th>"
    return f'<div class="tw"><table><thead><tr><th>Model</th>{heads}</tr></thead><tbody>{body}</tbody></table></div>'


# Aşamalar ve süreler
def hours(x):
    return f"{x / 3600:.2f}"


stage_tbl = ""
for cal, ad, bolme in (("seed10", "10 seed", "Sabit (ana bölme)"),
                       ("cv", "5-fold CV", "5 kat, her kayıt bir kez testte")):
    for rr in (2, 3):
        d = sel(cal, rr)
        new = d[d.kaynak == "yeni eğitim"]
        old = d[d.kaynak != "yeni eğitim"]
        seeds_new = sorted(new.seed.unique())
        seeds_old = sorted(old.seed.unique())
        rng = lambda x: f"{x[0]}–{x[-1]}" if len(x) > 2 and x == list(range(x[0], x[-1] + 1)) else ", ".join(map(str, x))  # noqa: E731
        sd = f"{rng(seeds_old)} (mevcut) + {rng(seeds_new)} (yeni)" if len(old) else rng(seeds_new)
        stage_tbl += (f"<tr><td>{ad}</td><td>{rr} s{' (ana)' if rr == 2 else ' (ek)'}</td><td>{esc(bolme)}</td><td>{sd}</td>"
                      f"<td class=n>{len(d)}</td><td class=n>{len(new)}</td><td class=n>{hours(new.train_sec.sum())}</td>"
                      f"<td class=n>{new[new.cell == 'rnn'].train_sec.mean():.0f} / {new[new.cell == 'lstm'].train_sec.mean():.0f}</td></tr>")
tot_new_h = sel("seed10")[sel("seed10").kaynak == "yeni eğitim"].train_sec.sum() / 3600 + sel("cv").train_sec.sum() / 3600

fold_tbl = "".join(
    f"<tr><td>Fold {f}</td><td>{', '.join(sp['test'])}</td><td>{', '.join(sp['val'])}</td><td class=n>{len(sp['train'])}</td></tr>"
    for f, sp in enumerate(folds))

lr_tbl = ""
for _, r in lr.iterrows():
    fk = f"{int(r.fold_kazanc)}/5" if r.cal == "cv" else "–"
    lr_tbl += (f"<tr><td>{'10 seed' if r.cal == 'seed10' else '5-fold CV'}</td><td>{r.v}</td><td>{r.rr} s</td>"
               f"<td class=n>{delta(r.fark)}</td><td class=n>{r.kazanc}/{r.n}</td><td class=n>{fk}</td>"
               f"<td class=n>{pfmt(r.p)}</td><td class=n>{pfmt(r.p_holm)}</td></tr>")

rr_tbl = ""
for cal in ("cv", "seed10"):
    for v in SV:
        for c, cl in CELLS:
            x = rrt[(rrt.cal == cal) & (rrt.v == v) & (rrt.cell == c)].set_index("k")
            rr_tbl += (f"<tr><td>{'5-fold CV' if cal == 'cv' else '10 seed'}</td><td>{v} {cl}</td>"
                       + "".join(f"<td class=n>{delta(x.loc[k, 'fark'])}<br><small>p {pfmt(x.loc[k, 'p'])}</small></td>" for k, _ in METRICS)
                       + "</tr>")

# kayıt bazında (CV, v2 LSTM)
pr2 = per_rec[(per_rec.rr == 2) & (per_rec.surum == "v2") & (per_rec.cell == "lstm")].set_index("kayit")
pr3 = per_rec[(per_rec.rr == 3) & (per_rec.surum == "v2") & (per_rec.cell == "lstm")].set_index("kayit")
rec_fold = {r: f for f, sp in enumerate(folds) for r in sp["test"]}
rec_tbl = "".join(
    f"<tr><td>{k}</td><td>{k[0]}</td><td class=n>{rec_fold[k]}</td><td class=n>{int(r.n)}</td><td class=n>%{100*r.gercek:.0f}</td>"
    f"<td class=n>%{100*r.tahmin:.0f}</td><td class=n>{r.dogruluk:.2f}</td><td class=n>{pr3.loc[k, 'dogruluk']:.2f}</td></tr>"
    for k, r in pr2.sort_values("dogruluk").iterrows())
corr2 = np.corrcoef(pr2.gercek, pr2.tahmin)[0, 1]
corr3 = np.corrcoef(pr3.gercek, pr3.tahmin)[0, 1]
grp_acc = pr2.groupby(pr2.index.str[0]).dogruluk.mean()
worst = pr2.sort_values("dogruluk").head(3)

weak_tbl = "".join(
    f"<tr><td>{'10 seed' if r.calisma == 'seed10' else '5-fold CV'}</td><td>{int(r.rr)} s</td>"
    f"<td class=n>{'–' if r.calisma == 'seed10' else int(r.fold)}</td><td class=n>{int(r.seed)}</td><td class=n>{r.roc_auc:.3f}</td>"
    f"<td class=n>{int(r.best_epoch)} / {int(r.epochs_run)}</td></tr>" for _, r in weak.iterrows())
weak_n = weak.groupby(["calisma", "rr"]).size()

# ---------- ilk karşılaştırma (3 seed, dört deney) ----------
def load_sk(fp):
    d = pd.read_csv(fp)
    d["esik"] = d["esik"].astype(str)
    for k, _ in METRICS:
        d[k + "_std"] = d[k].str.split("±").str[1].astype(float)
    return d


m3 = load_sk(R / "metrics" / "surum_karsilastirma.csv").merge(
    load_sk(E / "metrics" / "surum_karsilastirma.csv"), on=["surum", "model", "esik"], suffixes=("_2", "_3"))
old_sections = ""
for key, name, desc, mdir in VERS:
    body = ""
    for e, elab in (("0.5", "Eşik 0.5"), ("youden", "Youden eşiği (doğrulamadan)")):
        body += f'<tr class="grp"><td colspan="5">{elab}</td></tr>'
        for mk, ml in METRICS:
            if e == "youden" and mk == "roc_auc":
                continue
            for mod in ["RNN", "LSTM"]:
                r = m3[(m3.surum == key) & (m3.model == mod) & (m3.esik == e)].iloc[0]
                body += (f"<tr><td>{ml}</td><td>{mod}</td><td class=n>{ms(r[mk + '_ort_2'], r[mk + '_std_2'])}</td>"
                         f"<td class=n>{ms(r[mk + '_ort_3'], r[mk + '_std_3'])}</td><td class=n>{delta(r[mk + '_ort_3'] - r[mk + '_ort_2'])}</td></tr>")
    t2, t3 = pd.read_csv(R / mdir / "train_runs.csv"), pd.read_csv(E / mdir / "train_runs.csv")
    trow = "".join(
        f"<tr><td>{c.upper()}</td><td class=n>{t2[t2.cell == c].best_epoch.mean():.1f} → {t3[t3.cell == c].best_epoch.mean():.1f}</td>"
        f"<td class=n>{t2[t2.cell == c].best_val_loss.mean():.3f} → {t3[t3.cell == c].best_val_loss.mean():.3f}</td>"
        f"<td class=n>{t2[t2.cell == c].train_sec.mean():.0f} → {t3[t3.cell == c].train_sec.mean():.0f}</td></tr>" for c in ("rnn", "lstm"))
    old_sections += f"""
<h4>{esc(name)}</h4><p class="muted">{esc(desc)}</p>
<div class="tw"><table><thead><tr><th>Metrik</th><th>Model</th><th class=n>2 s</th><th class=n>3 s</th><th class=n>Fark</th></tr></thead>
<tbody>{body}</tbody></table></div>
<div class="tw"><table><thead><tr><th>Model</th><th class=n>En iyi epoch (2 s → 3 s)</th><th class=n>En iyi val_loss</th><th class=n>Süre, s</th></tr></thead>
<tbody>{trow}</tbody></table></div>"""

# ---------- ön işleme ----------
p2 = pd.read_csv(R / "metrics" / "preprocess_report.csv").set_index("kayit")
p3 = pd.read_csv(E / "metrics" / "preprocess_report.csv").set_index("kayit")
prep_rows = ""
for c, lb in [("atilan_rr", "Atılan RR"), ("atilan_bosluk", "Boşluktan atılan dk"), ("atilan_az_atis", "Az atıştan atılan dk"),
              ("atilan_kenar", "Kenardan atılan dk"), ("kalan_dk", "Kalan örnek (dk)"), ("apne_dk", "Apne dk")]:
    x2, x3 = int(p2[c].sum()), int(p3[c].sum())
    prep_rows += f"<tr><td>{lb}</td><td class=n>{x2:,}</td><td class=n>{x3:,}</td><td class=n>{x3 - x2:+,}</td></tr>".replace(",", ".")
dif = (p3[["atilan_rr", "kalan_dk", "apne_dk"]] - p2[["atilan_rr", "kalan_dk", "apne_dk"]])
dif = dif[dif.kalan_dk != 0].sort_values("kalan_dk", ascending=False)
rec_rows = "".join(f"<tr><td>{k}</td><td class=n>{int(r.atilan_rr):+}</td><td class=n>{int(r.kalan_dk):+}</td><td class=n>{int(r.apne_dk):+}</td></tr>"
                   for k, r in dif.iterrows())
n_kurt, n_kurt_apne = int(p3.kalan_dk.sum() - p2.kalan_dk.sum()), int(p3.apne_dk.sum() - p2.apne_dk.sum())

# ======================================================================= özet sayılar
v2l_cv2, v2l_cv3 = agg("cv", 2, "v2", "lstm", "roc_auc"), agg("cv", 3, "v2", "lstm", "roc_auc")
v2l_s10 = agg("seed10", 2, "v2", "lstm", "roc_auc")
v2l_s3 = agg("seed10", 2, "v2", "lstm", "roc_auc", seeds=[0, 1, 2])
v2l_pool = pool(2, "v2", "lstm")
lr_v2cv2 = lr[(lr.cal == "cv") & (lr.v == "v2") & (lr.rr == 2)].iloc[0]
lr_v1cv2 = lr[(lr.cal == "cv") & (lr.v == "v1") & (lr.rr == 2)].iloc[0]
lr_v1s10 = lr[(lr.cal == "seed10") & (lr.v == "v1") & (lr.rr == 2)].iloc[0]
lr_v2s10 = lr[(lr.cal == "seed10") & (lr.v == "v2") & (lr.rr == 2)].iloc[0]
auc_rr = rrt[auc_mask]
auc_p_min = auc_rr.p.min()
rr_v2l_cv = rrt[(rrt.cal == "cv") & (rrt.v == "v2") & (rrt.cell == "lstm") & (rrt.k == "roc_auc")].iloc[0]
sig_list = rrt[rrt.p < 0.05]
def yon(cal, k):
    return float(rrt[(rrt.cal == cal) & (rrt.k == k)].fark.mean())


q25, q75 = runs[(runs.surum == "v2") & (runs.cell == "lstm")].roc_auc.quantile([.25, .75])
_c = sel("cv", v="v2", cell="lstm").pivot_table(index=["fold", "seed"], columns="rr", values="roc_auc")
_ok = (_c[2] >= .65) & (_c[3] >= .65)
weak_eff = (float((_c[3] - _c[2]).mean()), float((_c[3] - _c[2])[_ok].mean()), int(_ok.sum()), len(_c))
sig_txt = "; ".join(f"{'CV' if r.cal == 'cv' else '10 seed'} {r.v} {r.cell.upper()} {dict(METRICS)[r.k]} ({r.fark:+.3f}, p {pfmt(r.p)})"
                    for _, r in sig_list.iterrows()) or "yok"

print("v2 LSTM 2 s: 3 seed", v2l_s3[:2], "10 seed", v2l_s10[:2], "CV", v2l_cv2[:2], "havuz", v2l_pool)
print(lr.round(4).to_string())
print("3s-2s AUC p:", auc_rr[["cal", "v", "cell", "fark", "p", "p_holm"]].round(3).to_string())
print("p<0.05 (3s-2s, tüm metrikler):", sig_txt, f"| {n_rr_sig}/{n_rr_tests}")
print("F1 istisnası:", fail[["calisma", "rr", "surum", "cell", "fold", "seed", "roc_auc"]].to_string())
print("kararsız v2 LSTM:", weak_n.to_dict())
print("kayıt r:", round(corr2, 3), round(corr3, 3), "grup doğruluk:", grp_acc.round(3).to_dict())

# ======================================================================= sayfa
page = f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RR üst sınırı ve sağlamlık analizi — 2 s (ana) vs 3 s (ek deney)</title>
<style>
:root {{ color-scheme: light;
  --bg:#ffffff; --surface:#f6f6f4; --text:#191919; --muted:#666666; --line:#e7e7e7;
  --s1:#257de0; --s2:#f47230; --t1:#84b9f3; --t2:#257de0; --t3:#0f4a96; --up:#006c10; --dn:#c62828; }}
@media (prefers-color-scheme: dark) {{ :root {{ color-scheme: dark;
  --bg:#191919; --surface:#222220; --text:#efefef; --muted:#9c9c9c; --line:#303030;
  --s1:#338ced; --s2:#e76624; --t1:#1757ac; --t2:#338ced; --t3:#9dc8f7; --up:#53c556; --dn:#eb6263; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--text); font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif }}
main {{ max-width:960px; margin:0 auto; padding:40px 20px 80px }}
h1 {{ font-size:26px; margin:0 0 4px }} h2 {{ font-size:19px; margin:44px 0 10px; padding-top:12px; border-top:1px solid var(--line) }}
h3 {{ font-size:16px; margin:26px 0 4px }} h4 {{ font-size:15px; margin:22px 0 2px }}
.muted, small {{ color:var(--muted) }} small {{ font-size:12px }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:22px 0 }}
.kpi {{ background:var(--surface); border-radius:10px; padding:14px 16px }}
.kpi b {{ display:block; font-size:24px; font-variant-numeric:tabular-nums }} .kpi span {{ color:var(--muted); font-size:13px }}
.tw {{ overflow-x:auto }}
table {{ border-collapse:collapse; width:100%; margin:10px 0; font-size:14px }}
th, td {{ padding:6px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; vertical-align:top }}
th {{ font-weight:600; color:var(--muted); font-size:13px }}
.n {{ text-align:right; font-variant-numeric:tabular-nums }}
tr.grp td {{ background:var(--surface); font-weight:600; font-size:13px }}
.d {{ font-variant-numeric:tabular-nums }} .d.up {{ color:var(--up) }} .d.dn {{ color:var(--dn) }}
.legend {{ display:flex; flex-wrap:wrap; gap:18px; font-size:13px; color:var(--muted); margin:6px 0 }}
.legend i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px }}
.legend i.s1, .chart .s1 {{ background:var(--s1); fill:var(--s1) }} .legend i.s2, .chart .s2 {{ background:var(--s2); fill:var(--s2) }}
.legend i.t1, .chart .t1 {{ background:var(--t1); fill:var(--t1) }} .legend i.t2, .chart .t2 {{ background:var(--t2); fill:var(--t2) }}
.legend i.t3, .chart .t3 {{ background:var(--t3); fill:var(--t3) }}
.chart {{ width:100%; height:auto; display:block }}
.chart .grid {{ stroke:var(--line); stroke-width:1 }} .chart .ref {{ stroke:var(--muted); stroke-dasharray:3 3 }}
.chart .ax {{ fill:var(--muted); font-size:11px }} .chart .lab {{ fill:var(--text); font-size:12px }}
.chart .val {{ fill:var(--text); font-size:10.5px; font-variant-numeric:tabular-nums }}
.chart .err {{ stroke:var(--text); stroke-width:1.2; opacity:.55 }}
.chart .hit {{ fill:transparent }} .chart .bar:hover .hit {{ fill:var(--surface) }}
.note {{ background:var(--surface); border-left:3px solid var(--muted); padding:10px 14px; border-radius:6px; margin:14px 0 }}
.note.warn {{ border-left-color:var(--dn) }}
details {{ margin:8px 0 }} summary {{ cursor:pointer; color:var(--muted); font-size:13px }}
ul {{ padding-left:20px }} li {{ margin:5px 0 }} code {{ font-size:13px }}
</style></head>
<body><main>
<h1>RR üst sınırı ve sağlamlık analizi</h1>
<p class="muted">EKG ile uyku apnesi tespiti · SimpleRNN vs LSTM · PhysioNet Apnea-ECG, 35 kayıt · <b>2 s ana sonuç</b>, 3 s ek deney</p>

<div class="note"><b>Karar:</b> RR üst sınırı <b>2.0 s</b> ana deney olarak kalıyor. <b>3.0 s</b> (apne sonu bradikardisini korumak
için denenen sınır) ek deney olarak raporlanıyor. Gerekçe: 10 seed ve 5-fold CV'de 3 s'nin ayırma gücünü (AUC) artırdığına dair
tutarlı bir işaret görülmedi. En iyi modelde (v2 LSTM) 5-fold CV'de 2 s'nin ortalaması daha yüksek ve daha az çöken eğitim var; 10 seed'de ikisi neredeyse eşit.</div>

<div class="kpis">
  <div class="kpi"><span>v2 LSTM · 5-fold CV · 2 s</span><b>{v2l_cv2[0]:.3f}</b><span>ROC-AUC, 5 fold ort. ± {v2l_cv2[1]:.3f} · havuz {v2l_pool[0]:.3f}</span></div>
  <div class="kpi"><span>v2 LSTM · 10 seed · 2 s</span><b>{v2l_s10[0]:.3f}</b><span>ROC-AUC ± {v2l_s10[1]:.3f} (ilk 3 seed: {v2l_s3[0]:.3f})</span></div>
  <div class="kpi"><span>LSTM − RNN · v2 · CV · 2 s</span><b>{lr_v2cv2.fark:+.3f}</b><span>AUC farkı · LSTM {int(lr_v2cv2.fold_kazanc)}/5 fold'da önde</span></div>
  <div class="kpi"><span>3 s − 2 s · v2 LSTM · CV</span><b>{rr_v2l_cv.fark:+.3f}</b><span>AUC farkı · p = {pfmt(rr_v2l_cv.p)} (n = {rr_v2l_cv.n})</span></div>
</div>

<h2>1. Kısa sonuç</h2>
<ul>
  <li><b>2 s ile 3 s arasında AUC farkı gösterilemedi.</b> Sekiz eşleştirilmiş AUC karşılaştırmasının (10 seed ve CV, v1/v2, RNN/LSTM) en küçük p değeri {pfmt(auc_p_min)}. Bu, "iki sınır eşit" demek değil; bu veri ve bu tasarımla bir farkı ayırt edemediğimiz anlamına geliyor.</li>
  <li><b>Eşik 0.5'teki davranış da tutarlı değil.</b> 10 seed'de (sabit test seti) 3 s ile model daha az "apne" diyor (specificity ortalama {yon("seed10", "specificity"):+.3f}, recall {yon("seed10", "sensitivity"):+.3f}); 5-fold CV'de ise yön tersine dönüyor (specificity {yon("cv", "specificity"):+.3f}, recall {yon("cv", "sensitivity"):+.3f}). Yani 10 seed'de görülen etki o 7 test kişisine özgü olabilir. Tüm metriklerdeki {n_rr_tests} testten {n_rr_sig} tanesi p &lt; 0.05 verdi ({esc(sig_txt)}); bu kadar test yapılınca birkaçının şansla bu sınırın altına düşmesi beklenir.</li>
  <li><b>LSTM, kişi bazlı normalizasyonla (v2) RNN'den belirgin şekilde iyi:</b> CV'de AUC farkı {lr_v2cv2.fark:+.3f}, 5 fold'un {int(lr_v2cv2.fold_kazanc)}'inde LSTM önde. Ana deneyde (v1) fark küçük ve tutarsız: CV'de {lr_v1cv2.fark:+.3f} ({int(lr_v1cv2.fold_kazanc)}/5 fold), 10 seed'de {lr_v1s10.fark:+.3f}.</li>
  <li><b>Seed sayısı önemliydi:</b> 2 s v2 LSTM ilk 3 seed'de {v2l_s3[0]:.3f} iken 10 seed'de {v2l_s10[0]:.3f}. İlk seed'ler şanslı denk gelmiş; tek başına 3 seed bu farkları güvenilir ölçmeye yetmiyor.</li>
  <li><b>Kişiden kişiye fark büyük:</b> v2 LSTM'de (2 s, CV) kayıt bazında doğruluk {pr2.dogruluk.min():.2f} ile {pr2.dogruluk.max():.2f} arasında. En zor kayıtlar ağır apneli olanlar ({', '.join(worst.index)}).</li>
</ul>

<h2>2. Nasıl test edildi?</h2>
<p>Her aşamada RNN ve LSTM aynı hiperparametrelerle eğitildi; tek fark hücre tipi. Bölme her zaman <b>kişiye (kayda) göre</b>: bir kaydın dakikaları ya eğitimde, ya doğrulamada ya da testte.
10 seed ve CV'de iki deney çalıştırıldı: <b>v1</b> (RR + R-genliği, normalizasyon eğitim setinden) ve <b>v2</b> (aynı öznitelikler, her kayıt kendi istatistiğiyle normalize).</p>
<div class="tw"><table>
<thead><tr><th>Aşama</th><th>RR sınırı</th><th>Bölme</th><th>Seed'ler</th><th class=n>Eğitim</th><th class=n>Yeni</th><th class=n>Yeni, saat</th><th class=n>Ort. RNN / LSTM, s</th></tr></thead>
<tbody>{stage_tbl}</tbody></table></div>
<p class="muted">10 seed'in sabit bölmesinin test kayıtları: {', '.join(base_split['test'])}. Seed 0–2 sonuçları yeniden eğitilmedi; mevcut tahmin dosyalarından alındı (2 s: git etiketi <code>rrmax-2s</code>, 3 s: <code>results/ek_deney_rr3/</code>). Bu çalışmada yeni yapılan toplam saf eğitim süresi {tot_new_h:.1f} saat (tahmin ve veri yükleme hariç).</p>

<h3>5-fold CV bölmeleri</h3>
<p class="muted">Her fold'da test 4 a + 1 b + 2 c kaydı (gruplar orantılı), doğrulama 5 kayıt, eğitim 23 kayıt. 35 kaydın her biri tam bir kez testte. Fold 0'ın test kayıtları ana bölmeyle aynı (aynı rastgele sıralamadan geliyor), doğrulama kayıtları farklı.</p>
<div class="tw"><table><thead><tr><th>Fold</th><th>Test</th><th>Doğrulama</th><th class=n>Eğitim kayıt</th></tr></thead><tbody>{fold_tbl}</tbody></table></div>

<h2>3. Ana sonuçlar (RR üst sınırı 2 s)</h2>
<h3>ROC-AUC, üç aşamada</h3>
<p class="muted">AUC, modelin apne ve normal dakikaları ne kadar iyi ayırdığını eşikten bağımsız ölçer (0.5 = yazı tura). Çizgi = ± 1 std. 3 ve 10 seed'de std seed'ler arası; CV'de 5 fold arası (yani kişi gruplarına göre) değişkenlik.</p>
{legend(ST)}
{bar_chart(stage_rows, ST, "2 s ROC-AUC: 3 seed, 10 seed ve 5-fold CV", ref=0.5)}

<h3>5-fold CV · eşik 0.5</h3>
<p class="muted">Önce her fold'da 3 seed ortalaması, sonra 5 fold'un ortalaması ± std. <b>Havuz AUC</b>: bir seed'in 35 kayıttaki tüm test tahminleri birleştirilip tek AUC hesaplanır; 3 seed'in ort. ± std'si.</p>
{main_table("cv", 2)}
<details><summary>5-fold CV · Youden eşiği</summary>{main_table("cv", 2, "youden")}</details>

<h3>10 seed · sabit bölme · eşik 0.5</h3>
<p class="muted">Test kayıtları {', '.join(base_split['test'])}. 10 seed'in ortalaması ± std.</p>
{main_table("seed10", 2)}
<details><summary>10 seed · Youden eşiği</summary>{main_table("seed10", 2, "youden")}</details>

<h2>4. LSTM mi, RNN mi?</h2>
<p class="muted">LSTM − RNN AUC farkı, aynı seed (ve CV'de aynı fold) eşleştirilerek. p: Wilcoxon işaretli sıra testi; Holm: bu tablodaki 8 test için çoklu karşılaştırma düzeltmesi.</p>
<div class="tw"><table>
<thead><tr><th>Aşama</th><th>Deney</th><th>RR</th><th class=n>Ort. fark</th><th class=n>LSTM önde (çift)</th><th class=n>LSTM önde (fold)</th><th class=n>p</th><th class=n>p (Holm)</th></tr></thead>
<tbody>{lr_tbl}</tbody></table></div>
<div class="note"><b>p değerlerini nasıl okumalı?</b> 10 seed'de tüm seed'ler <b>aynı 7 test kişisini</b> kullanır; p değeri yalnızca eğitim rastgeleliğine karşı bir ölçüdür, yeni kişilere genelleme hakkında bir şey söylemez.
CV'de 15 çift var ama bağımsız kişi grubu sayısı 5; fold düzeyinde 5/5'lik bir sonuç bile iki yönlü işaret testinde en iyi ihtimalle p = 0.0625 verir.
Bu yüzden v2'deki LSTM üstünlüğünü "her fold'da ve her iki RR sınırında tekrarlanan, tutarlı bir eğilim" olarak yorumlamak, "kanıtlandı" demekten daha doğru.</div>

<h2>5. Kişi bazında sonuçlar (v2 LSTM, 5-fold CV)</h2>
<p class="muted">Her kayıt kendi fold'unun modeliyle test edildi (3 seed ortalaması, eşik 0.5). Gerçek ve tahmin edilen apne oranı arasındaki korelasyon: 2 s'de r = {corr2:.2f}, 3 s'de r = {corr3:.2f}.
Grup ortalaması doğruluk: a {grp_acc['a']:.2f} · b {grp_acc['b']:.2f} · c {grp_acc['c']:.2f}.</p>
<details><summary>35 kaydın tablosu (doğruluğa göre, en zordan başlayarak)</summary>
<div class="tw"><table><thead><tr><th>Kayıt</th><th>Grup</th><th class=n>Fold</th><th class=n>Dakika</th><th class=n>Gerçek apne</th><th class=n>Tahmini apne (2 s)</th><th class=n>Doğruluk 2 s</th><th class=n>Doğruluk 3 s</th></tr></thead>
<tbody>{rec_tbl}</tbody></table></div></details>

<h2>6. Ek deney: RR üst sınırı 3 s</h2>
<p>Hipotez: 2 s sınırı apne sonundaki uzun RR'leri (bradikardi) siliyor; 3 s ile bu bilgi korunursa sonuç iyileşir. Model, bölmeler, seed'ler ve tüm hiperparametreler aynı; tek fark <code>rr_max</code>.</p>

<h3>Veri üzerindeki etki</h3>
<div class="tw"><table><thead><tr><th>35 kayıt toplamı</th><th class=n>2 s</th><th class=n>3 s</th><th class=n>Fark</th></tr></thead><tbody>{prep_rows}</tbody></table></div>
<details><summary>Örnek sayısı değişen kayıtlar (3 s − 2 s)</summary>
<div class="tw"><table><thead><tr><th>Kayıt</th><th class=n>Atılan RR</th><th class=n>Kalan dk</th><th class=n>Apne dk</th></tr></thead><tbody>{rec_rows}</tbody></table></div></details>
<p class="muted">3 s ile {n_kurt} dakika geri geldi ({n_kurt_apne}'i apne). Bu kayıtlar ana bölmede eğitim setinde; CV'de ise fold'a göre eğitim, doğrulama ya da test setine düşüyorlar.</p>

<h3>ROC-AUC · 5-fold CV</h3>
{legend(RS)}
{bar_chart(cv_rr_rows, RS, "5-fold CV ROC-AUC: 2 s ve 3 s", ref=0.5)}
<h3>ROC-AUC · 10 seed</h3>
{legend(RS)}
{bar_chart(s10_rr_rows, RS, "10 seed ROC-AUC: 2 s ve 3 s", ref=0.5)}

<h3>Tüm metriklerde 3 s − 2 s farkı (eşik 0.5)</h3>
<p class="muted">▲ 3 s daha yüksek · ▼ daha düşük (specificity'de yüksek iyi, recall'da da yüksek iyi; ikisi genelde ters yönde hareket ediyor). p: eşleştirilmiş Wilcoxon (CV n = 15, 10 seed n = 10). {n_rr_tests} test yapıldığı için tek tek p &lt; 0.05 sonuçlarına temkinli bakılmalı; AUC'deki 8 testin Holm düzeltmeli en küçük p değeri {pfmt(auc_rr.p_holm.min())}.</p>
<div class="tw"><table><thead><tr><th>Aşama</th><th>Model</th>{''.join(f'<th class=n>{l}</th>' for _, l in METRICS)}</tr></thead><tbody>{rr_tbl}</tbody></table></div>

<h3>3 s'deki tam tablolar</h3>
<details><summary>5-fold CV · 3 s · eşik 0.5</summary>{main_table("cv", 3)}</details>
<details><summary>5-fold CV · 3 s · Youden eşiği</summary>{main_table("cv", 3, "youden")}</details>
<details><summary>10 seed · 3 s · eşik 0.5</summary>{main_table("seed10", 3)}</details>
<details><summary>10 seed · 3 s · Youden eşiği</summary>{main_table("seed10", 3, "youden")}</details>

<h3>Çöken eğitimler (v2 LSTM, AUC &lt; 0.65)</h3>
<p class="muted">v2 LSTM eğitimlerinin ortadaki yarısının AUC'si {q25:.2f}–{q75:.2f} arasında. 0.65'in altında kalan eğitimler ortalamayı belirgin şekilde aşağı çekiyor. CV'de 2 s'de {int(weak_n.get(('cv', 2), 0))}, 3 s'de {int(weak_n.get(('cv', 3), 0))}; 10 seed'de 2 s'de {int(weak_n.get(('seed10', 2), 0))}, 3 s'de {int(weak_n.get(('seed10', 3), 0))} eğitim. CV'de v2 LSTM'in 3 s − 2 s AUC farkı tüm {weak_eff[3]} çiftte {weak_eff[0]:+.3f}; iki taraftan biri çökmüş çiftler çıkarılınca ({weak_eff[2]} çift kalıyor) {weak_eff[1]:+.3f}. Yani 3 s'deki ortalama düşüş büyük ölçüde bu birkaç eğitimden geliyor. Neden çöktüklerini (ör. geri gelen uzun RR'lerin doğrulama setine düşmesi) doğrulamadık.</p>
<div class="tw"><table><thead><tr><th>Aşama</th><th>RR</th><th class=n>Fold</th><th class=n>Seed</th><th class=n>ROC-AUC</th><th class=n>En iyi / çalışan epoch</th></tr></thead><tbody>{weak_tbl}</tbody></table></div>

<h3>İlk karşılaştırma: 3 seed, dört deney</h3>
<p class="muted">10 seed ve CV'den önceki ilk adım: sabit bölme, seed 0–2, v1/v2/v3/v3b. Ortalama ± std (3 seed).</p>
<details><summary>Dört deneyin tüm metrikleri (2 s ve 3 s)</summary>{old_sections}</details>

<h2>7. İstisnalar ve dikkat edilecekler</h2>
<div class="note warn"><b>Başarısız eğitim ve F1 istisnası.</b> Aşağıdaki eğitimde model eşik 0.5'te neredeyse hiç "apne" demedi; dediği dakikaların hiçbiri gerçekten apne değildi (TP = 0, tablodaki sayılara bakın).
Precision ve recall 0 olunca F1 = 2PR/(P+R) formülü 0/0 verir ve kayıtta F1 <b>tanımsız (NaN)</b> görünür. Bu raporda F1, eşdeğer tanım olan 2TP / (2TP + FP + FN) ile
<b>0</b> alındı. Daha önce sohbette verilen CV tablosunda bu eğitim F1 ortalamasının <b>dışında</b> bırakılmıştı; iki değer aşağıda yan yana. Bu eğitimin AUC'si 0.5'in altında, yani rastgeleden de kötü; ROC-AUC ve diğer metriklerde ortalamaya dahil.</div>
<div class="tw"><table><thead><tr><th>Eğitim</th><th class=n>ROC-AUC</th><th class=n>Eşik</th><th class=n>TP / FP / FN</th><th class=n>F1 ort. (0 ile)</th><th class=n>F1 ort. (dışlanınca)</th></tr></thead><tbody>{fail_rows}</tbody></table></div>
<p class="muted">"F1 ort." sütunları o eğitimin ait olduğu hücrenin (3 s · v1 · LSTM) 5-fold CV ortalamasıdır. Youden eşiğinde aynı eğitimin F1'i {fail.f1_youden.iloc[0]:.3f} (tanımlı).</p>
<ul>
  <li><b>Youden eşiği doğrulama setinden:</b> kod eşiği doğrulama tahminlerinden seçiyor. 10 seed ve CV'deki 200 eğitimin hepsinde kayıtlı eşik, doğrulama tahminlerinden yeniden hesaplananla aynı; test tahminlerinden hesaplanan eşikle eşleşen eğitim yok. Doğrulama ve test kayıtları her bölmede ayrık.</li>
  <li><b>Değerlendirme önbelleği hatası:</b> <code>evaluate.py</code> eskiden, model yeniden eğitilse bile tahmin önbelleğini kullanabiliyordu; düzeltildi (önbellek yalnızca modelden yeniyse kullanılıyor). 2 s ve 3 s'nin 3 seed'lik tahminlerinin doğru modelden geldiği, kayıtlı <code>best_val_loss</code> ile karşılaştırılarak 24/24 ve 24/24 doğrulandı. 10 seed ve CV tahminleri her eğitimden hemen sonra doğrudan modelden alındı.</li>
  <li><b>2 s seed 0–2 model dosyaları (.keras) yok:</b> 3 s yeniden eğitimi aynı klasöre yazdığında üzerlerine yazıldı; git'te de yoklardı. Tahminleri, metrikleri ve eğitim kayıtları <code>rrmax-2s</code> etiketinde ve ana klasörlerde tam; metrikler bunlardan yeniden hesaplanabilir, ama bu üç model yeniden tahmin için kullanılamaz.</li>
  <li><b>Küçük veri:</b> 35 kişi; CV'de her fold 7 test kişisi. Kişiler arası fark, seed ve RR sınırından kaynaklanan farklardan çok daha büyük.</li>
  <li><b>R-tepeleri otomatik:</b> <code>.qrs</code> konumları uzman işareti değil, otomatik dedektör çıktısı. 2–3 s arası RR'ler gerçek bradikardi de olabilir, kaçırılmış atım da; ikisi ayırt edilemiyor.</li>
</ul>

<p class="muted" style="margin-top:40px">Üretildiği betik: <code>src/rapor_html.py</code>. Kaynaklar: <code>results/saglamlik/</code> (10 seed, CV, fold'lar), <code>results/</code> (2 s, 3 seed), <code>results/ek_deney_rr3/</code> (3 s, 3 seed), <code>data/processed_rr2</code> ve <code>data/processed_rr3</code> (etiketler).</p>
</main></body></html>"""

OUT.write_text(page, encoding="utf-8")
print(OUT)
