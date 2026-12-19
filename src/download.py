"""PhysioNet Apnea-ECG veritabanından 35 öğrenme kaydını indirir.

Her kayıt için: .hea (başlık), .dat (EKG sinyali), .apn (dakikalık apne etiketi),
.qrs (makine üretimi kalp atışı konumları).

Kullanım:  python src/download.py
"""
import sys

import wfdb

from utils import all_records, load_config, path

EXTS = ["hea", "dat", "apn", "qrs"]


def missing_files(raw_dir, records):
    return [f"{r}.{e}" for r in records for e in EXTS if not (raw_dir / f"{r}.{e}").exists()]


def main():
    cfg = load_config()
    records = all_records(cfg)
    raw_dir = path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    todo = sorted({f.split(".")[0] for f in missing_files(raw_dir, records)})
    if todo:
        print(f"{len(todo)} kayıt indiriliyor -> {raw_dir}")
        wfdb.dl_database(cfg["data"]["db_name"], str(raw_dir), records=todo,
                         annotators=["apn", "qrs"], overwrite=False)
    else:
        print("Tüm kayıtlar zaten mevcut, indirme atlandı.")

    missing = missing_files(raw_dir, records)
    if missing:
        print(f"EKSİK {len(missing)} dosya: {missing}")
        sys.exit(1)
    print(f"Tamam: {len(records)} kayıt x {len(EXTS)} dosya = {len(records) * len(EXTS)} dosya hazır.")


if __name__ == "__main__":
    main()
