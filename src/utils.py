"""Ortak yardımcılar: config yükleme, seed sabitleme, cihaz bilgisi."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

# Proje kökü: bu dosyanın bir üst klasörü. Yollar buna göre çözülür,
# böylece kod nereden çalıştırılırsa çalıştırılsın (Colab dahil) aynı davranır.
ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p = cfg["preprocess"]
    expected = (2 * p["context_min"] + 1) * 60 * p["resample_hz"]
    assert p["window_len"] == expected, (
        f"window_len ({p['window_len']}) context/resample ile uyuşmuyor, {expected} olmalı"
    )
    return cfg


def all_records(cfg: dict) -> list[str]:
    """Tüm kayıtları a, b, c sırasıyla düz liste olarak döndürür."""
    return [r for group in cfg["data"]["records"].values() for r in group]


def path(rel: str) -> Path:
    """config'teki göreli yolu proje köküne göre mutlak yola çevirir."""
    return ROOT / rel


FEATURES = {"rr_amp": [0, 1], "rr": [0]}   # X sütunları: 0 = RR, 1 = R-genliği


def exp_dirs(cfg: dict, norm: str, feat: str = "rr_amp") -> dict:
    """Deneyin çıktı klasörleri. Ana deney (train, rr_amp) eski yerinde kalır,
    diğerleri results/<norm>_norm[_sadece_rr]/ altına."""
    r = cfg["results"]
    if feat == "rr":
        base = path(f"results/{norm}_norm_sadece_rr")
        d = {k: base / k for k in ("metrics", "figures", "models")}
    elif norm == "train":
        d = {k: path(r[f"{k}_dir"]) for k in ("metrics", "figures", "models")}
    else:
        base = path(f"results/{norm}_norm")
        d = {k: base / k for k in ("metrics", "figures", "models")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed: int) -> None:
    """Python, NumPy ve TensorFlow rastgeleliğini sabitler."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)


def device_info() -> str:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    return f"GPU: {[g.name for g in gpus]}" if gpus else "GPU yok, CPU kullanılıyor"
