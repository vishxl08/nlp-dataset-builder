import csv
import os
import re
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PARALLEL = os.path.join(BASE_DIR, "konkani_parallel.csv")
OUTPUT_EN_KO = os.path.join(BASE_DIR, "konkani_english_konkani.csv")
OUTPUT_MONO = os.path.join(BASE_DIR, "konkani_mono.csv")
OUTPUT_MONO_DEVANAGARI = os.path.join(BASE_DIR, "konkani_mono_devanagari.csv")
OUTPUT_MONO_KANNADA = os.path.join(BASE_DIR, "konkani_mono_kannada.csv")
OUTPUT_MONO_ROMAN = os.path.join(BASE_DIR, "konkani_mono_roman.csv")

DATA_FILES = {
    "data1": os.path.join(BASE_DIR, "data1.csv"),
    "data2": os.path.join(BASE_DIR, "data2.csv"),
    "data3": os.path.join(BASE_DIR, "data3.csv"),
    "data4": os.path.join(BASE_DIR, "data4.csv"),
    "data5": os.path.join(BASE_DIR, "data5.csv"),
    "data6": os.path.join(BASE_DIR, "data6.csv"),
    "data7": os.path.join(BASE_DIR, "data7.csv"),
    "data8": os.path.join(BASE_DIR, "data8.csv"),
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")


def detect_script(text: str) -> str:
    if DEVANAGARI_RE.search(text):
        return "Devanagari"
    if KANNADA_RE.search(text):
        return "Kannada"
    return "Unknown"


def normalize_text(text: str) -> str:
    return " ".join(text.split()).strip()


def read_csv_text_rows(path: str, text_field: str, source_label: str, script_field: str = None):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for line in reader:
            if text_field not in line:
                continue
            text = normalize_text(line[text_field])
            if not text:
                continue
            source = line.get("source") or source_label
            script = line.get(script_field) if script_field else detect_script(text)
            if not script or script == "Unknown":
                script = detect_script(text)
            rows.append({"text": text, "source": source, "script": script})
    return rows


def read_generic_text_rows(path: str, source_label: str, header_prefix: str = None, script_override: str = None):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for i, raw in enumerate(f):
            line = normalize_text(raw)
            if not line:
                continue
            if i == 0 and header_prefix and line.lower().startswith(header_prefix.lower()):
                continue
            script = script_override if script_override else detect_script(line)
            rows.append({"text": line, "source": source_label, "script": script})
    return rows


def read_parallel_rows(path: str):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for line in reader:
            if "instruction" in line and "response" in line:
                source_text = normalize_text(line["instruction"])
                target_text = normalize_text(line["response"])
            elif "input_text" in line and "target_text" in line:
                source_text = normalize_text(line["input_text"])
                target_text = normalize_text(line["target_text"])
            else:
                continue
            if not source_text or not target_text:
                continue
            rows.append({"input_text": source_text, "target_text": target_text})
    return rows


def build_mono_corpus():
    mono_rows = []
    seen = set()

    for label, path in [("data1.csv", DATA_FILES["data1"]), ("data2.csv", DATA_FILES["data2"])]:
        if not os.path.exists(path):
            continue
        rows = read_csv_text_rows(path, "text", label)
        for row in rows:
            key = row["text"]
            if key not in seen:
                seen.add(key)
                mono_rows.append(row)

    if os.path.exists(DATA_FILES["data3"]):
        rows = read_csv_text_rows(DATA_FILES["data3"], "text", "data3.csv", script_field="script")
        for row in rows:
            key = row["text"]
            if key not in seen:
                seen.add(key)
                mono_rows.append(row)

    if os.path.exists(DATA_FILES["data4"]):
        rows = read_generic_text_rows(DATA_FILES["data4"], "data4.csv", header_prefix="devanagri")
        for row in rows:
            if not row["script"] or row["script"] == "Unknown":
                row["script"] = detect_script(row["text"])
            key = row["text"]
            if key not in seen:
                seen.add(key)
                mono_rows.append(row)

    if os.path.exists(DATA_FILES["data7"]):
        rows = read_generic_text_rows(DATA_FILES["data7"], "data7.csv", header_prefix="kannada_konkani")
        for row in rows:
            if not row["script"] or row["script"] == "Unknown":
                row["script"] = detect_script(row["text"])
            key = row["text"]
            if key not in seen:
                seen.add(key)
                mono_rows.append(row)

    if os.path.exists(DATA_FILES["data8"]):
        rows = read_generic_text_rows(DATA_FILES["data8"], "data8.csv", header_prefix="kannada_konkani", script_override="Roman")
        for row in rows:
            key = row["text"]
            if key not in seen:
                seen.add(key)
                mono_rows.append(row)

    return mono_rows


def write_csv(path: str, rows, fieldnames):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_parallel_csv(path: str, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["input_text", "target_text"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    print("Preparing Konkani datasets...")

    if os.path.exists(DATA_FILES["data5"]):
        shutil.copyfile(DATA_FILES["data5"], OUTPUT_PARALLEL)
        print(f"Saved parallel dataset: {OUTPUT_PARALLEL}")
    else:
        print(f"Missing translation file: {DATA_FILES['data5']}")

    if os.path.exists(DATA_FILES["data6"]):
        en_ko_rows = read_parallel_rows(DATA_FILES["data6"])
        if en_ko_rows:
            write_parallel_csv(OUTPUT_EN_KO, en_ko_rows)
            print(f"Saved English-Konkani parallel dataset: {OUTPUT_EN_KO} ({len(en_ko_rows)} rows)")
        else:
            print(f"No usable rows found in {DATA_FILES['data6']}")
    else:
        print(f"Missing English-Konkani file: {DATA_FILES['data6']}")

    mono_rows = build_mono_corpus()
    write_csv(OUTPUT_MONO, mono_rows, ["text", "source", "script"])
    print(f"Saved monolingual corpus: {OUTPUT_MONO} ({len(mono_rows)} rows)")

    devanagari = [row for row in mono_rows if row["script"] == "Devanagari"]
    kannada = [row for row in mono_rows if row["script"] == "Kannada"]
    roman = [row for row in mono_rows if row["script"] == "Roman"]
    write_csv(OUTPUT_MONO_DEVANAGARI, devanagari, ["text", "source", "script"])
    write_csv(OUTPUT_MONO_KANNADA, kannada, ["text", "source", "script"])
    write_csv(OUTPUT_MONO_ROMAN, roman, ["text", "source", "script"])

    print(f"Saved Devanagari split: {OUTPUT_MONO_DEVANAGARI} ({len(devanagari)} rows)")
    print(f"Saved Kannada split:    {OUTPUT_MONO_KANNADA} ({len(kannada)} rows)")
    print(f"Saved Roman split:      {OUTPUT_MONO_ROMAN} ({len(roman)} rows)")

    print("Done.")


if __name__ == "__main__":
    main()
