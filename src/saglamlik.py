"""Sağlamlık deneyleri: RR üst sınırı 2 s vs 3 s, (a) 10 seed, (b) 5-fold kişi bazlı CV.

Ana deney koduna dokunmaz; aynı ön işleme, model, eğitim ve metrik fonksiyonlarını kullanır.
Tek fark: 2 s ve 3 s verisi ayrı klasörlerde (data/processed_rr2, data/processed_rr3) tutulur.

Çalışmalar
  seed10 : sabit bölme (split.json), seed 0-9. Seed 0-2 mevcut sonuçlardan alınır
           (2 s: git etiketi rrmax-2s, 3 s: results/ altındaki güncel dosyalar), 3-9 yeni eğitilir.
  cv     : 5 katlı kişi (kayıt) bazlı çapraz doğrulama, her fold'da 7 test kaydı (4a+1b+2c);
           kalan 28 kayıttan 5'i doğrulama, 23'ü eğitim. Seed 0-2. Her kayıt tam 1 kez testte.

Deneyler: v1 = RR+genlik, eğitimden normalizasyon; v2 = RR+genlik, kayıt bazında normalizasyon.

Kullanım:
  python src/saglamlik.py --calisma seed10     # sonra: --calisma cv
  python src/saglamlik.py --ozet               # tabloyu yazdır
  python src/saglamlik.py --hazirla            # sadece veri + bölmeler + seed 0-2 içe alma (eğitim yok)

Klasörler (mevcut results/ dosyalarına YAZILMAZ, sadece okunur):
  results/saglamlik/veri/                      ön işleme raporları (rr2, rr3)
  results/saglamlik/seed10/rr{2,3}/runs.csv    her satır bir model x seed
  results/saglamlik/seed10/rr{2,3}/{v1,v2}/{models,history,preds}/
  results/saglamlik/cv/folds.json              5 kat kayıt listeleri
  results/saglamlik/cv/rr{2,3}/runs.csv
  results/saglamlik/cv/rr{2,3}/{v1,v2}/fold{0-4}/{models,history,preds}/
Yarıda kesilirse aynı komut kaldığı yerden devam eder (biten satırlar atlanır).
"""
import argparse
import copy
import io
import json
import subprocess
import time

import numpy as np
import pandas as pd
from tensorflow import keras

from dataset import SPLITS, _quotas, check_no_leak, load_splits
from evaluate import metrics_at, youden_threshold
from models import CELLS
from preprocess import process_record
from train import train_one
from utils import all_records, load_config, path

OUT = path("results/saglamlik")
VARIANTS = {"v1": ("train", "rr_amp"), "v2": ("kayit", "rr_amp")}
RR_VALUES = (2, 3)
OLD_DIRS = {"v1": "results/metrics", "v2": "results/kayit_norm/metrics"}   # seed 0-2 kaynakları
MET = ["accuracy", "sensitivity", "specificity", "precision", "f1"]
KEY = ["calisma", "rr", "surum", "fold", "cell", "seed"]


# ---------------------------------------------------------------- klasörler
def runs_file(cal: str, rr: int):
    return OUT / cal / f"rr{rr}" / "runs.csv"


def run_dir(cal: str, rr: int, ver: str, fold: int):
    d = OUT / cal / f"rr{rr}" / ver
    d = d / f"fold{fold}" if cal == "cv" else d
    for sub in ("models", "history", "preds"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- veri
def cfg_rr(cfg: dict, rr: int) -> dict:
    c = copy.deepcopy(cfg)
    c["preprocess"]["rr_max"] = float(rr)
    c["data"]["processed_dir"] = f"data/processed_rr{rr}"
    return c


def prepare(cfg: dict, rr: int) -> dict:
    """rr_max = rr ile ön işle (klasör zaten tamsa atla)."""
    c = cfg_rr(cfg, rr)
    d = path(c["data"]["processed_dir"])
    recs = all_records(c)
    if d.exists() and all((d / f"{r}.npz").exists() for r in recs):
        return c
    d.mkdir(parents=True, exist_ok=True)
    print(f"Ön işleme: rr_max = {rr} s -> {d}", flush=True)
    rep = pd.DataFrame([process_record(r, c) for r in recs])
    (OUT / "veri").mkdir(parents=True, exist_ok=True)
    rep.to_csv(OUT / "veri" / f"preprocess_rr{rr}.csv", index=False)
    print(f"  kalan örnek {rep.kalan_dk.sum()}, apne {rep.apne_dk.sum()}", flush=True)
    return c


def base_split(cfg: dict) -> dict:
    return json.loads((path(cfg["results"]["metrics_dir"]) / "split.json")
                      .read_text(encoding="utf-8"))["records"]


def cv_folds(cfg: dict, k: int = 5) -> list[dict]:
    """Gruba göre katmanlı 5 kat: her kat 4a + 1b + 2c test; kalandan 5 doğrulama (orantılı)."""
    groups, seed = cfg["data"]["records"], cfg["split"]["split_seed"]
    rng = np.random.default_rng(seed)
    parts = {}
    for g, recs in groups.items():
        assert len(recs) % k == 0, f"{g} grubu {k} kata eşit bölünmüyor"
        parts[g] = np.array_split(rng.permutation(recs), k)
    folds = []
    for f in range(k):
        test = sorted(r for g in groups for r in parts[g][f])
        rest = {g: [r for r in recs if r not in test] for g, recs in groups.items()}
        q = _quotas({g: len(v) for g, v in rest.items()}, cfg["split"]["n_val"])
        r2 = np.random.default_rng(seed + 100 + f)
        val, train = [], []
        for g, recs in rest.items():
            p = list(r2.permutation(recs))
            val += p[: q[g]]
            train += p[q[g]:]
        sp = {"train": sorted(train), "val": sorted(val), "test": test}
        check_no_leak(sp)
        assert [len(sp[s]) for s in SPLITS] == [23, 5, 7], [len(sp[s]) for s in SPLITS]
        folds.append(sp)
    tested = [r for sp in folds for r in sp["test"]]
    assert sorted(tested) == sorted(all_records(cfg)), "her kayıt tam bir kez testte olmalı"
    return folds


# ---------------------------------------------------------------- metrikler / kayıt
def score(yv, pv, yt, pt) -> dict:
    row = {"roc_auc": float(metrics_at(yt, pt, 0.5)["roc_auc"])}
    thr = youden_threshold(yv, pv)
    for name, t in (("05", 0.5), ("youden", thr)):
        m = metrics_at(yt, pt, t)
        row.update({f"{k}_{name}": float(m[k]) for k in MET})
    row["youden_esik"] = thr
    return row


def all_runs() -> pd.DataFrame:
    fs = sorted(OUT.glob("*/rr*/runs.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=KEY)


def done_keys() -> set:
    return set(map(tuple, all_runs()[KEY].astype(str).values))


def append(row: dict) -> None:
    f = runs_file(row["calisma"], row["rr"])
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)


def keyof(row: dict) -> tuple:
    return tuple(str(row[k]) for k in KEY)


# ---------------------------------------------------------------- seed 0-2'yi içe al
def _git_bytes(p: str) -> bytes:
    return subprocess.run(["git", "show", f"rrmax-2s:{p}"], capture_output=True, check=True,
                          cwd=path(".")).stdout


def import_existing(cfg: dict) -> None:
    done = done_keys()
    for rr in RR_VALUES:
        c = prepare(cfg, rr)
        for ver, (norm, feat) in VARIANTS.items():
            data = load_splits(c, norm, feat, split=base_split(cfg))
            yv, yt = data["val"]["y"], data["test"]["y"]
            src = OLD_DIRS[ver]
            runs = (pd.read_csv(io.BytesIO(_git_bytes(f"{src}/train_runs.csv"))) if rr == 2
                    else pd.read_csv(path(src) / "train_runs.csv"))
            for cell in CELLS:
                for seed in (0, 1, 2):
                    row = {"calisma": "seed10", "rr": rr, "surum": ver, "fold": -1, "cell": cell,
                           "seed": seed}
                    if keyof(row) in done:
                        continue
                    f = f"{src}/preds_{cell}_s{seed}.npz"
                    d = np.load(io.BytesIO(_git_bytes(f))) if rr == 2 else np.load(path(f))
                    assert len(d["val"]) == len(yv) and len(d["test"]) == len(yt), f"boyut uyuşmuyor: {f}"
                    tr = runs[(runs.cell == cell) & (runs.seed == seed)].iloc[0]
                    row.update(score(yv, d["val"], yt, d["test"]))
                    row.update({"best_epoch": int(tr.best_epoch), "epochs_run": int(tr.epochs_run),
                                "best_val_loss": float(tr.best_val_loss), "train_sec": float(tr.train_sec),
                                "kaynak": "rrmax-2s etiketi" if rr == 2 else "results/ (3 s)",
                                "test_kayitlari": " ".join(base_split(cfg)["test"])})
                    # kopya: orijinal dosyaya dokunulmaz
                    np.savez_compressed(run_dir("seed10", rr, ver, -1) / "preds" / f"{cell}_s{seed}.npz",
                                        val=d["val"], test=d["test"])
                    append(row)
                    print(f"içe alındı: rr{rr} {ver} {cell} s{seed}  AUC {row['roc_auc']:.3f}", flush=True)


# ---------------------------------------------------------------- eğitim
def jobs_for(calisma: str, cfg: dict) -> list:
    if calisma == "seed10":
        sp = base_split(cfg)
        return [("seed10", rr, ver, -1, sp, cell, s)
                for rr in RR_VALUES for ver in VARIANTS for s in range(3, 10) for cell in CELLS]
    folds = cv_folds(cfg)
    (OUT / "cv").mkdir(parents=True, exist_ok=True)
    (OUT / "cv" / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    return [("cv", rr, ver, f, folds[f], cell, s)
            for rr in RR_VALUES for ver in VARIANTS for f in range(5) for s in (0, 1, 2) for cell in CELLS]


def run(calisma: str, cfg: dict, limit: int | None = None) -> None:
    done = done_keys()
    jobs = [j for j in jobs_for(calisma, cfg)
            if keyof(dict(zip(KEY, (j[0], j[1], j[2], j[3], j[5], j[6])))) not in done]
    print(f"{calisma}: {len(jobs)} eğitim kaldı", flush=True)
    if limit:
        jobs = jobs[:limit]
    cache, t_start = {}, time.time()
    for i, (cal, rr, ver, fold, sp, cell, seed) in enumerate(jobs, 1):
        c = prepare(cfg, rr)
        norm, feat = VARIANTS[ver]
        ck = (rr, ver, fold)
        if ck not in cache:
            cache.clear()
            cache[ck] = load_splits(c, norm, feat, split=sp)
        data = cache[ck]
        tag = f"{cal}_rr{rr}_{ver}" + (f"_fold{fold}" if cal == "cv" else "")
        rd = run_dir(cal, rr, ver, fold)
        hdir, mdir = rd / "history", rd / "models"
        keras.backend.clear_session()
        r = train_one(cell, seed, data, c, c["train"]["max_epochs"], hdir, mdir)
        model = keras.models.load_model(mdir / f"{cell}_s{seed}.keras")
        pv = model.predict(data["val"]["X"], batch_size=512, verbose=0).ravel()
        pt = model.predict(data["test"]["X"], batch_size=512, verbose=0).ravel()
        np.savez_compressed(rd / "preds" / f"{cell}_s{seed}.npz", val=pv, test=pt)
        row = {"calisma": cal, "rr": rr, "surum": ver, "fold": fold, "cell": cell, "seed": seed,
               **score(data["val"]["y"], pv, data["test"]["y"], pt),
               "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
               "best_val_loss": r["best_val_loss"], "train_sec": r["train_sec"], "kaynak": "yeni eğitim",
               "test_kayitlari": " ".join(sp["test"])}
        append(row)
        el = time.time() - t_start
        print(f"[{i}/{len(jobs)}] {tag} {cell} s{seed}: AUC {row['roc_auc']:.3f} F1 {row['f1_05']:.3f} "
              f"| {r['train_sec']:.0f} s | geçen {el/3600:.1f} sa, kalan ~{el/i*(len(jobs)-i)/3600:.1f} sa",
              flush=True)


# ---------------------------------------------------------------- özet
def summary() -> pd.DataFrame:
    d = all_runs()
    cols = ["roc_auc"] + [f"{m}_05" for m in MET]
    g = d.groupby(["calisma", "surum", "cell", "rr"])[cols]
    out = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    out["n"] = g.size()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calisma", choices=["seed10", "cv"])
    ap.add_argument("--ozet", action="store_true")
    ap.add_argument("--limit", type=int, help="en fazla bu kadar eğitim yap ve çık (bellek için: her eğitim ayrı süreçte)")
    ap.add_argument("--hazirla", action="store_true", help="veri + bölmeler + seed 0-2 içe alma, eğitim yok")
    a = ap.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.hazirla or a.calisma == "seed10":
        import_existing(cfg)
        cv_folds_saved = jobs_for("cv", cfg)   # folds.json yazılır
    if a.calisma:
        run(a.calisma, cfg, a.limit)
    if a.ozet or (a.calisma and not a.limit):
        pd.set_option("display.width", 250)
        print(summary().to_string())


if __name__ == "__main__":
    main()
