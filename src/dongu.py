"""saglamlik.py'yi her eğitim için ayrı süreçte çalıştırır (TensorFlow belleği birikmesin).

Kullanım:  python src/dongu.py cv        (veya seed10)
Ekrana yalnız özet satırları basar; tam çıktı results/saglamlik/<calisma>/log.txt'ye eklenir.
Kesilirse aynı komut kaldığı yerden devam eder.
"""
import os
import subprocess
import sys
from pathlib import Path

cal = sys.argv[1] if len(sys.argv) > 1 else "cv"
assert cal in ("seed10", "cv"), "kullanım: python src/dongu.py cv|seed10"
src = Path(__file__).resolve().parent
log = src.parent / "results" / "saglamlik" / cal / "log.txt"
log.parent.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

while True:
    p = subprocess.run([sys.executable, str(src / "saglamlik.py"), "--calisma", cal, "--limit", "1"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    with open(log, "a", encoding="utf-8") as f:
        f.write(p.stdout + p.stderr)
    for line in p.stdout.splitlines():
        if line.startswith("[") or "eğitim kaldı" in line:
            print(line, flush=True)
    if p.returncode != 0:
        print(f"HATA (çıkış kodu {p.returncode}):\n" + "\n".join(p.stderr.splitlines()[-15:]), flush=True)
        sys.exit(p.returncode)
    if f"{cal}: 0 eğitim kaldı" in p.stdout:
        print("Bitti.", flush=True)
        break
