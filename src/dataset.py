"""Kayıt (kişi) bazında eğitim/doğrulama/test bölmesi, standardizasyon ve sınıf ağırlıkları.

Kural: bir kaydın tüm dakikaları tek bir kümede olur (kişi sızıntısı yok).
Normalizasyon istatistikleri ve sınıf ağırlıkları SADECE eğitim kümesinden hesaplanır.

Kullanım:  python src/dataset.py      (bölmeyi oluşturur, results/metrics/split.json yazar)
"""
import json

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from utils import FEATURES, load_config, path

SPLITS = ("train", "val", "test")


def _quotas(group_sizes: dict, n: int) -> dict:
    """n kaydı gruplara boyutlarıyla orantılı dağıt (en büyük kalan yöntemi)."""
    total = sum(group_sizes.values())
    exact = {g: n * s / total for g, s in group_sizes.items()}
    q = {g: int(np.floor(v)) for g, v in exact.items()}
    for g in sorted(exact, key=lambda g: exact[g] - q[g], reverse=True)[: n - sum(q.values())]:
        q[g] += 1
    return q


def make_split(cfg: dict) -> dict:
    """Gruplara göre katmanlı, seed'e bağlı kayıt bölmesi."""
    s = cfg["split"]
    groups = cfg["data"]["records"]
    sizes = {g: len(r) for g, r in groups.items()}
    assert s["n_train"] + s["n_val"] + s["n_test"] == sum(sizes.values())
    q_test, q_val = _quotas(sizes, s["n_test"]), _quotas(sizes, s["n_val"])

    rng = np.random.default_rng(s["split_seed"])
    split = {k: [] for k in SPLITS}
    for g, recs in groups.items():
        recs = list(rng.permutation(recs))
        split["test"] += recs[: q_test[g]]
        split["val"] += recs[q_test[g]: q_test[g] + q_val[g]]
        split["train"] += recs[q_test[g] + q_val[g]:]
    split = {k: sorted(v) for k, v in split.items()}
    assert len(split["train"]) == s["n_train"], (len(split["train"]), s["n_train"])
    check_no_leak(split)
    return split


def check_no_leak(split: dict) -> None:
    """Sızıntı kontrolü: hiçbir kayıt iki kümede birden olamaz."""
    tr, va, te = (set(split[k]) for k in SPLITS)
    assert not tr & va, f"SIZINTI train∩val: {tr & va}"
    assert not tr & te, f"SIZINTI train∩test: {tr & te}"
    assert not va & te, f"SIZINTI val∩test: {va & te}"


def _load_records(cfg: dict, records: list[str]):
    X, y, rec, minute = [], [], [], []
    for r in records:
        d = np.load(path(cfg["data"]["processed_dir"]) / f"{r}.npz")
        X.append(d["X"]); y.append(d["y"]); minute.append(d["minute_idx"])
        rec += [r] * len(d["y"])
    return (np.concatenate(X), np.concatenate(y).astype(np.float32),
            np.array(rec), np.concatenate(minute))


def load_splits(cfg: dict, norm: str | None = None, feat: str | None = None,
                split: dict | None = None) -> dict:
    """split.json'daki bölmeyi yükler; standardize edilmiş diziler + sınıf ağırlıkları döndürür.

    norm: 'train' (istatistik yalnızca eğitimden) veya 'kayit' (her kayıt kendi istatistiğiyle).
          Verilmezse config'teki normalization kullanılır.
    feat: 'rr_amp' (RR + R-genliği) veya 'rr' (sadece RR). Verilmezse config'teki features.
    split: {'train','val','test': [kayıtlar]} verilirse split.json yerine bu kullanılır (ör. CV fold'u).
    Dönüş: {'train'|'val'|'test': {'X','y','record','minute_idx'},
            'class_weight': {0: w0, 1: w1}, 'scaler': {'mean','std'}, 'split': {...}}
    """
    split_file = path(cfg["results"]["metrics_dir"]) / "split.json"
    if split is not None:
        split = {k: list(split[k]) for k in SPLITS}
    elif split_file.exists():
        split = json.loads(split_file.read_text(encoding="utf-8"))["records"]
    else:
        split = make_split(cfg)
    check_no_leak(split)

    data = {}
    for k in SPLITS:
        X, y, rec, minute = _load_records(cfg, split[k])
        data[k] = {"X": X, "y": y, "record": rec, "minute_idx": minute}
    feat = feat or cfg.get("features", "rr_amp")
    cols = FEATURES[feat]
    for k in SPLITS:
        data[k]["X"] = np.ascontiguousarray(data[k]["X"][..., cols])

    # Örnek düzeyinde de kontrol: kayıt kimlikleri kesişmiyor
    assert not set(data["train"]["record"]) & set(data["test"]["record"])

    norm = norm or cfg.get("normalization", "train")
    if norm == "train":
        # Z-score: öznitelik başına, eğitimdeki tüm örnek ve zaman adımları üzerinden
        mean = data["train"]["X"].mean(axis=(0, 1))
        std = data["train"]["X"].std(axis=(0, 1))
        for k in SPLITS:
            data[k]["X"] = ((data[k]["X"] - mean) / std).astype(np.float32)
        scaler = {"tip": "train", "mean": mean.tolist(), "std": std.tolist()}
    elif norm == "kayit":
        # Her kayıt kendi istatistiğiyle: kişiye özgü taban (ör. elektrot kaynaklı genlik) silinir.
        # Etiket kullanılmaz; ama test kaydının kendi etiketsiz sinyali kullanılır (transdüktif).
        for k in SPLITS:
            X, rec = data[k]["X"], data[k]["record"]
            for r in np.unique(rec):
                m = rec == r
                X[m] = (X[m] - X[m].mean(axis=(0, 1))) / X[m].std(axis=(0, 1))
            data[k]["X"] = X.astype(np.float32)
        scaler = {"tip": "kayit"}
    else:
        raise ValueError(f"bilinmeyen normalizasyon: {norm}")

    ytr = data["train"]["y"].astype(int)
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    data["class_weight"] = {0: float(w[0]), 1: float(w[1])}
    scaler["features"] = feat
    data["scaler"] = scaler
    data["split"] = split
    return data


def main():
    cfg = load_config()
    split = make_split(cfg)
    out = path(cfg["results"]["metrics_dir"]) / "split.json"
    out.write_text(json.dumps({"split_seed": cfg["split"]["split_seed"], "records": split},
                              indent=2, ensure_ascii=False), encoding="utf-8")

    data = load_splits(cfg, "train")
    summary = {}
    for k in SPLITS:
        y = data[k]["y"]
        groups = {g: sum(r.startswith(g) for r in split[k]) for g in "abc"}
        summary[k] = {"kayit": len(split[k]), "grup": groups, "ornek": int(len(y)),
                      "apne": int(y.sum()), "apne_orani": round(float(y.mean()), 4)}
        print(f"{k:5s}: {len(split[k]):2d} kayıt {groups} | {len(y):5d} örnek | apne %{100 * y.mean():.1f}"
              f" | {', '.join(split[k])}")

    Xtr = data["train"]["X"]
    print(f"Eğitim sonrası z-score kontrol: ortalama {Xtr.mean(axis=(0, 1)).round(4)}, "
          f"std {Xtr.std(axis=(0, 1)).round(4)}")
    print(f"Scaler (eğitimden): ortalama {np.round(data['scaler']['mean'], 4)}, "
          f"std {np.round(data['scaler']['std'], 4)}")
    print(f"Sınıf ağırlıkları (eğitimden): {data['class_weight']}")
    print("Sızıntı kontrolü: GEÇTİ (üç küme arasında ortak kayıt yok)")

    payload = json.loads(out.read_text(encoding="utf-8"))
    payload.update({"summary": summary, "scaler": data["scaler"], "class_weight": data["class_weight"]})
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
