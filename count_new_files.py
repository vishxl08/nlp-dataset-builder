from pathlib import Path
BASE = Path(__file__).resolve().parent
for name in ['data6.csv', 'data7.csv', 'data8.csv']:
    p = BASE / name
    with p.open('r', encoding='utf-8-sig', newline='') as f:
        count = sum(1 for _ in f)
    print(f"{name}: {count}")
