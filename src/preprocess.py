"""Ön işleme: EKG kaydı -> dakika başına (window_len, 2) RR + R-genlik dizisi.

Adımlar (her kayıt için):
  1. .qrs atış konumlarını gerçek R-tepesine kaydır (records.snap_to_peak).
  2. RR aralığı (s) ve R-tepe genliği (|mV|) çıkar; rr_min–rr_max (config) dışındaki RR'leri at.
  3. Kısa median filtre ile tek tük yanlış tespitleri bastır.
  4. Her etiketli dakika için ±context_min dakikalık bağlam penceresi; sığmayanı / bozuk olanı at.
  5. Pencerede iki seriyi resample_hz'e kübik spline ile yeniden örnekle -> (window_len, 2).

Çıktı: data/processed/<kayit>.npz (X, y, minute_idx) ve results/metrics/preprocess_report.csv

Kullanım:  python src/preprocess.py
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import medfilt

from records import group_of, read_beats, read_ecg, read_labels, snap_to_peak
from utils import all_records, load_config, path


def beat_series(ecg: np.ndarray, beats: np.ndarray, cfg: dict):
    """Temizlenmiş (zaman, RR, genlik) serileri. Her değer atışın kendi zamanına atanır."""
    fs, p = cfg["data"]["fs"], cfg["preprocess"]
    peaks = snap_to_peak(ecg, beats, fs, p["r_search_ms"])
    t = peaks / fs
    rr = np.diff(t)                      # RR_i = t_i - t_{i-1}, t_i zamanına ait
    amp = np.abs(ecg[peaks])[1:]
    t = t[1:]
    ok = (rr >= p["rr_min"]) & (rr <= p["rr_max"])
    t, rr, amp = t[ok], rr[ok], amp[ok]
    k = p["median_kernel"]
    return t, medfilt(rr, k), medfilt(amp, k), int((~ok).sum())


def process_record(name: str, cfg: dict):
    fs, p = cfg["data"]["fs"], cfg["preprocess"]
    ecg = read_ecg(cfg, name)
    sig_len_s = len(ecg) / fs
    minute_idx, y = read_labels(cfg, name)
    t, rr, amp, n_rr_removed = beat_series(ecg, read_beats(cfg, name), cfg)

    # Tüm gece için tek spline; her pencere bu eğriden örneklenir.
    spl_rr, spl_amp = CubicSpline(t, rr), CubicSpline(t, amp)

    c, hz, L = p["context_min"], p["resample_hz"], p["window_len"]
    min_beats = p["min_beats_per_min"] * (2 * c + 1)
    X, keep = [], []
    reasons = {"kenar": 0, "az_atis": 0, "bosluk": 0}
    for j, m in enumerate(minute_idx):
        w0, w1 = (m - c) * 60, (m + c + 1) * 60
        if w0 < 0 or w1 > sig_len_s:
            reasons["kenar"] += 1
            continue
        i0, i1 = np.searchsorted(t, [w0, w1])
        tw = t[i0:i1]
        if len(tw) < min_beats:
            reasons["az_atis"] += 1
            continue
        # Pencere kenarları dahil atışsız en uzun süre
        gaps = np.diff(np.concatenate([[w0], tw, [w1]]))
        if gaps.max() > p["max_gap_s"]:
            reasons["bosluk"] += 1
            continue
        grid = w0 + np.arange(L) / hz
        # Spline taşmasını fizyolojik aralığa kırp
        x_rr = np.clip(spl_rr(grid), p["rr_min"], p["rr_max"])
        x_amp = np.clip(spl_amp(grid), 0, None)
        X.append(np.stack([x_rr, x_amp], axis=1))
        keep.append(j)

    X = np.asarray(X, dtype=np.float32).reshape(-1, L, 2)
    yk, mk = y[keep], minute_idx[keep].astype(np.int32)
    assert len(X) == len(yk) == len(mk)
    assert not np.isnan(X).any(), f"{name}: NaN var"

    out = path(cfg["data"]["processed_dir"]) / f"{name}.npz"
    np.savez_compressed(out, X=X, y=yk, minute_idx=mk)
    return {
        "kayit": name, "grup": group_of(name), "etiketli_dk": len(y),
        "atilan_kenar": reasons["kenar"], "atilan_az_atis": reasons["az_atis"],
        "atilan_bosluk": reasons["bosluk"], "kalan_dk": len(yk),
        "apne_dk": int(yk.sum()), "apne_orani": float(yk.mean()) if len(yk) else np.nan,
        "atilan_rr": n_rr_removed,
    }


def main():
    cfg = load_config()
    path(cfg["data"]["processed_dir"]).mkdir(parents=True, exist_ok=True)
    rows = []
    for name in all_records(cfg):
        r = process_record(name, cfg)
        rows.append(r)
        print(f"{name}: {r['etiketli_dk']} -> {r['kalan_dk']} dk "
              f"(kenar {r['atilan_kenar']}, az atış {r['atilan_az_atis']}, boşluk {r['atilan_bosluk']}), "
              f"apne {r['apne_orani']:.1%}, atılan RR {r['atilan_rr']}")
    df = pd.DataFrame(rows)
    out = path(cfg["results"]["metrics_dir"]) / "preprocess_report.csv"
    df.to_csv(out, index=False)

    tot = df[["etiketli_dk", "atilan_kenar", "atilan_az_atis", "atilan_bosluk", "kalan_dk", "apne_dk"]].sum()
    print("\n=== TOPLAM ===")
    print(f"Etiketli dakika : {tot.etiketli_dk}")
    print(f"Atılan          : {tot.etiketli_dk - tot.kalan_dk} "
          f"(kenar {tot.atilan_kenar}, az atış {tot.atilan_az_atis}, boşluk {tot.atilan_bosluk})")
    print(f"Kalan örnek     : {tot.kalan_dk}")
    print(f"Apne / Normal   : {tot.apne_dk} ({tot.apne_dk / tot.kalan_dk:.1%}) / "
          f"{tot.kalan_dk - tot.apne_dk} ({1 - tot.apne_dk / tot.kalan_dk:.1%})")
    print(f"Rapor           : {out}")


if __name__ == "__main__":
    main()
