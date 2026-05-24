import csv
from pathlib import Path

BASE = Path(__file__).resolve().parent
files = [
    "konkani_parallel.csv",
    "konkani_mono.csv",
    "konkani_mono_devanagari.csv",
    "konkani_mono_kannada.csv",
]
for name in files:
    p = BASE / name
    rows = 0
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for _ in f:
            rows += 1
    print(f"{name}: size={p.stat().st_size} bytes, rows={rows - 1}")
print("--- sample mono ---")
with (BASE / "konkani_mono.csv").open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        if i >= 5:
            break
        print(row)
