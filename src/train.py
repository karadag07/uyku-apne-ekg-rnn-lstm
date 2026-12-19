"""RNN ve LSTM eğitimi (her hücre x her seed).

Kullanım:
  python src/train.py --all                    # 2 model x 3 seed, tam eğitim
  python src/train.py --all --epochs 2 --trial # hızlı deneme (sonuçlar ayrı klasöre)
  python src/train.py --cell lstm --seed 0
"""
import argparse
import json
import time

import pandas as pd
from tensorflow import keras

from dataset import load_splits
from models import CELLS, build_model, shared_hparams
from utils import FEATURES, device_info, exp_dirs, load_config, path, set_seed


def train_one(cell: str, seed: int, data: dict, cfg: dict, epochs: int, out_dir, model_dir) -> dict:
    set_seed(seed)
    t = cfg["train"]
    model = build_model(cell, cfg, data["train"]["X"].shape[-1])
    es = keras.callbacks.EarlyStopping(monitor=t["monitor"], patience=t["patience"],
                                       restore_best_weights=True, verbose=1)
    tag = f"{cell}_s{seed}"
    print(f"\n=== {tag} | parametre: {model.count_params():,} ===", flush=True)
    t0 = time.time()
    hist = model.fit(
        data["train"]["X"], data["train"]["y"],
        validation_data=(data["val"]["X"], data["val"]["y"]),
        epochs=epochs, batch_size=t["batch_size"], class_weight=data["class_weight"],
        callbacks=[es], shuffle=True, verbose=2,
    )
    secs = time.time() - t0

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / f"{tag}.keras")
    h = pd.DataFrame(hist.history)
    h.index.name = "epoch"
    h.index += 1
    h.to_csv(out_dir / f"history_{tag}.csv")
    best = int(h["val_loss"].idxmin())
    return {"cell": cell, "seed": seed, "params": model.count_params(), "train_sec": round(secs, 1),
            "epochs_run": len(h), "best_epoch": best, "best_val_loss": float(h["val_loss"].min()),
            "sec_per_epoch": round(secs / len(h), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=list(CELLS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--trial", action="store_true", help="çıktıları results/trial altına yaz")
    ap.add_argument("--norm", choices=["train", "kayit"], help="config'teki normalization'ı ezer")
    ap.add_argument("--feat", choices=list(FEATURES), help="config'teki features'ı ezer")
    a = ap.parse_args()

    cfg = load_config()
    print(device_info())
    epochs = a.epochs or cfg["train"]["max_epochs"]
    norm = a.norm or cfg.get("normalization", "train")
    feat = a.feat or cfg.get("features", "rr_amp")
    dirs = exp_dirs(cfg, norm, feat)
    out_dir = path("results/trial") if a.trial else dirs["metrics"]
    model_dir = path("results/trial/models") if a.trial else dirs["models"]
    print(f"Normalizasyon: {norm} | öznitelik: {feat} | çıktılar: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = ([(c, s) for c in CELLS for s in cfg["seeds"]] if a.all
            else [(a.cell, a.seed if a.seed is not None else cfg["seeds"][0])])
    data = load_splits(cfg, norm, feat)
    hp = {**shared_hparams(cfg), "normalization": norm, "features": feat}
    print("Ortak hiperparametreler (RNN ve LSTM için birebir aynı):", json.dumps(hp, ensure_ascii=False))
    print(f"Sınıf ağırlıkları: {data['class_weight']}")

    runs_file = out_dir / "train_runs.csv"
    for cell, seed in jobs:
        r = train_one(cell, seed, data, cfg, epochs, out_dir, model_dir)
        r["hparams"] = json.dumps(hp, ensure_ascii=False)
        print(f"--> {cell}_s{seed}: {r['epochs_run']} epoch, {r['train_sec']} s "
              f"({r['sec_per_epoch']} s/epoch), en iyi epoch {r['best_epoch']}", flush=True)
        prev = pd.read_csv(runs_file) if runs_file.exists() else pd.DataFrame()
        if len(prev):
            prev = prev[~((prev.cell == cell) & (prev.seed == seed))]
        pd.concat([prev, pd.DataFrame([r])]).to_csv(runs_file, index=False)


if __name__ == "__main__":
    main()
