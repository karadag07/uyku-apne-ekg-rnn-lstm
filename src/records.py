"""Tek bir Apnea-ECG kaydını okuma yardımcıları (notebook ve ön işleme ortak kullanır)."""
import numpy as np
import wfdb

from utils import path


def record_path(cfg: dict, name: str) -> str:
    return str(path(cfg["data"]["raw_dir"]) / name)


def read_ecg(cfg: dict, name: str) -> np.ndarray:
    """EKG sinyali (mV), 1 boyutlu dizi."""
    rec = wfdb.rdrecord(record_path(cfg, name))
    return rec.p_signal[:, 0]


def read_beats(cfg: dict, name: str) -> np.ndarray:
    """.qrs dosyasındaki R-tepe konumları (örnek indeksi)."""
    ann = wfdb.read_annotations(record_path(cfg, name), annotator="qrs")
    return np.asarray(ann.sample)


def read_labels(cfg: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Dakikalık apne etiketleri.

    Dönüş: (minute_idx, y) — minute_idx dakikanın kayıt içindeki sırası,
    y = 1 (A, apne) / 0 (N, normal).
    """
    ann = wfdb.read_annotations(record_path(cfg, name), annotator="apn")
    samples_per_min = cfg["data"]["fs"] * 60
    sample = np.asarray(ann.sample)
    assert np.all(sample % samples_per_min == 0), f"{name}: etiketler dakika başında değil"
    symbols = np.asarray(ann.symbol)
    assert set(symbols) <= {"A", "N"}, f"{name}: beklenmeyen etiket {set(symbols)}"
    return sample // samples_per_min, (symbols == "A").astype(np.int8)


def snap_to_peak(ecg: np.ndarray, beats: np.ndarray, fs: int, search_ms: float) -> np.ndarray:
    """Her .qrs konumunu ±search_ms içindeki en büyük |EKG| noktasına kaydırır.

    Neden: Apnea-ECG'deki .qrs işaretleri R-tepesinin ~40 ms önünde (QRS başlangıcı).
    Mutlak değer kullanılır çünkü bazı kayıtlarda (örn. a10) EKG ters kutuplu, tepe aşağı bakar.
    """
    w = int(round(search_ms / 1000 * fs))
    offsets = np.arange(-w, w + 1)
    idx = np.clip(beats[:, None] + offsets[None, :], 0, len(ecg) - 1)
    return idx[np.arange(len(beats)), np.abs(ecg[idx]).argmax(axis=1)]


def group_of(name: str) -> str:
    return name[0]
