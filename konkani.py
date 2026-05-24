# ============================================================
#  Konkani Abstract Summarizer — IndicBART Fine-Tuning
#  Low-Resource Language NLP Research
#  Dataset  : konkani_parallel.csv (columns: input_text, target_text)
#  Model    : ai4bharat/IndicBART
#  Metrics  : ROUGE-1, ROUGE-2, ROUGE-L
#  Platform : Google Colab (T4 GPU)
# ============================================================
# BEFORE RUNNING: Runtime → Change runtime type → T4 GPU


# ─────────────────────────────────────────
# CELL 1 — Install Dependencies
# ─────────────────────────────────────────

# !pip install transformers==4.40.0 datasets==2.18.0 accelerate==0.29.3 -q
# !pip install sentencepiece rouge-score scikit-learn -q
# !pip install torch --index-url https://download.pytorch.org/whl/cu118 -q

import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), "GB")


# ─────────────────────────────────────────
# CELL 2 — Mount Google Drive & Load Dataset
# ─────────────────────────────────────────

from google.colab import drive
drive.mount("/content/drive")

import pandas as pd
import re
import numpy as np

# ──────────────────────────────────────────────────────────────────
#  CONFIG — only change these values to match your setup
# ──────────────────────────────────────────────────────────────────
CSV_PATH   = "/content/drive/MyDrive/konkani_parallel.csv"
NROWS      = 150000    # start with 150k; set None to use all 2.8M (needs Colab Pro)
MODEL_NAME = "ai4bharat/IndicBART"
OUTPUT_DIR = "/content/drive/MyDrive/indicbart-konkani-summarizer"
MAX_INPUT  = 512       # max tokens for input document
MAX_TARGET = 128       # max tokens for generated summary
BATCH_SIZE = 8         # reduce to 4 if you get CUDA OOM error
EPOCHS     = 3
# ──────────────────────────────────────────────────────────────────

print(f"Loading {NROWS or 'ALL'} rows from dataset...")
df = pd.read_csv(CSV_PATH, nrows=NROWS)

print(f"Shape       : {df.shape}")
print(f"Columns     : {df.columns.tolist()}")
print(f"Null values :\n{df.isna().sum()}")
print("\nSample row:")
print("INPUT :", df["input_text"].iloc[4][:200])
print("TARGET:", df["target_text"].iloc[4][:200])


# ─────────────────────────────────────────
# CELL 3 — Data Preprocessing for Summarization
# ─────────────────────────────────────────
#
# Your dataset has two types of rows:
#
#  1. Structured rows (translation/generation tasks)
#     → target_text has long content with '### 1. The Konkani Answer'
#     → we extract the core Konkani paragraph as the SUMMARY label
#
#  2. Direct QA rows
#     → target_text is already a concise Konkani answer
#     → we use it directly as the SUMMARY
#
#  Model learns: long Konkani document → short Konkani abstract

def clean_text(text):
    """Remove markdown symbols and extra whitespace."""
    text = str(text)
    text = re.sub(r"\*\*|\*|__", "", text)          # bold / italic
    text = re.sub(r"#{1,6}\s", "", text)             # headers
    text = re.sub(r"\|.*?\|", "", text)              # tables
    text = re.sub(r"\[.*?\]\(.*?\)", "", text)       # markdown links
    text = re.sub(r"\n{3,}", "\n\n", text)           # triple+ newlines
    return text.strip()


def extract_konkani_summary(target_text):
    """
    From the long target_text extract the core Konkani paragraph
    to use as the summary label.
    """
    text = str(target_text)

    # Strategy 1 — Extract '**Konkani Text:**' block (translation rows)
    match = re.search(
        r"\*\*Konkani Text:\*\*\s*\n+(.*?)(?=\n\n\*\*English Translation|\n\n---|\Z)",
        text, re.DOTALL
    )
    if match:
        extracted = match.group(1).strip()
        extracted = re.sub(r"\*\*", "", extracted)
        if len(extracted) > 30:
            return extracted[:600]

    # Strategy 2 — 'The Konkani Answer' structured section
    match = re.search(
        r"1\. The Konkani Answer.*?\*\*(.*?)\*\*\s*\n\n",
        text, re.DOTALL
    )
    if match:
        extracted = match.group(1).strip()
        if len(extracted) > 30:
            return extracted[:600]

    # Strategy 3 — Transliterated result block (Romi Konkani rows)
    match = re.search(
        r"A\. Transliterated Result\s*\n+\*\*(.*?)\*\*",
        text, re.DOTALL
    )
    if match:
        extracted = match.group(1).strip()
        if len(extracted) > 30:
            return extracted[:600]

    # Strategy 4 — QA-style rows: take first real paragraph
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
    if paragraphs:
        first = clean_text(paragraphs[0])
        if len(first) > 20:
            return first[:400]

    # Fallback
    return clean_text(text[:400])


def prepare_summarization_rows(df):
    """
    Build the final summarization dataset.
    document = full target_text  (long Konkani response)
    summary  = extracted core Konkani paragraph
    """
    rows = []
    for _, row in df.iterrows():
        document = clean_text(row["target_text"])
        summary  = extract_konkani_summary(row["target_text"])

        # Quality filters
        if len(document) < 50 or len(summary) < 20:
            continue
        if len(summary) >= len(document):   # extraction failed
            continue

        rows.append({"document": document, "summary": summary})

    return pd.DataFrame(rows)


print("Preparing summarization dataset...")
summ_df = prepare_summarization_rows(df)

print(f"Total summarization pairs  : {len(summ_df)}")
print(f"Avg document length (chars): {summ_df['document'].str.len().mean():.0f}")
print(f"Avg summary  length (chars): {summ_df['summary'].str.len().mean():.0f}")
print("\n=== SAMPLE 1 ===")
print("DOCUMENT:", summ_df["document"].iloc[0][:400])
print("SUMMARY :", summ_df["summary"].iloc[0][:200])
print("\n=== SAMPLE 2 ===")
print("DOCUMENT:", summ_df["document"].iloc[5][:400])
print("SUMMARY :", summ_df["summary"].iloc[5][:200])


# ─────────────────────────────────────────
# CELL 4 — Load IndicBART Model & Tokenizer
# ─────────────────────────────────────────

from transformers import MBartForConditionalGeneration, AutoTokenizer

print(f"Loading tokenizer from {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    do_lower_case=False,
    use_fast=False,
    keep_accents=True        # IMPORTANT: preserves Konkani script characters
)

print("Loading model ...")
model = MBartForConditionalGeneration.from_pretrained(MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
model  = model.to(device)

print(f"Model loaded on : {device}")
print(f"Parameters      : {sum(p.numel() for p in model.parameters()):,}")

# Check which Konkani language codes are available
all_langs = list(tokenizer.lang_code_to_id.keys())
kok_codes = [l for l in all_langs if "kok" in l.lower() or "kan" in l.lower()]
print(f"Relevant lang codes : {kok_codes}")

# IndicBART Konkani codes:
#   <2kok_Deva>  =  Konkani Devanagari  (most common in your dataset)
#   <2kok_Knda>  =  Konkani Kannada script
KONKANI_LANG_CODE = "<2kok_Deva>"
print(f"Using lang code : {KONKANI_LANG_CODE}")


# ─────────────────────────────────────────
# CELL 5 — Train / Val / Test Split & Tokenization
# ─────────────────────────────────────────

from sklearn.model_selection import train_test_split
from datasets import Dataset

# 80 % train | 10 % val | 10 % test
train_df, temp_df = train_test_split(summ_df, test_size=0.2, random_state=42)
val_df,   test_df = train_test_split(temp_df,  test_size=0.5, random_state=42)

print(f"Train : {len(train_df)}")
print(f"Val   : {len(val_df)}")
print(f"Test  : {len(test_df)}")


def tokenize_function(examples):
    """
    Tokenize document → summary pairs for IndicBART.
    src_lang = Konkani Devanagari (document is Konkani)
    tgt_lang = Konkani Devanagari (summary is also Konkani)
    """
    tokenizer.src_lang = KONKANI_LANG_CODE

    # Tokenize input documents
    model_inputs = tokenizer(
        examples["document"],
        max_length=MAX_INPUT,
        truncation=True,
        padding="max_length"
    )

    # Tokenize target summaries
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            examples["summary"],
            max_length=MAX_TARGET,
            truncation=True,
            padding="max_length"
        )

    # Replace pad token id with -100 so it is ignored in the loss
    label_ids = [
        [(tok if tok != tokenizer.pad_token_id else -100) for tok in label]
        for label in labels["input_ids"]
    ]
    model_inputs["labels"] = label_ids
    return model_inputs


# Convert to HuggingFace Dataset objects
train_dataset = Dataset.from_pandas(train_df[["document", "summary"]].reset_index(drop=True))
val_dataset   = Dataset.from_pandas(val_df[["document", "summary"]].reset_index(drop=True))
test_dataset  = Dataset.from_pandas(test_df[["document", "summary"]].reset_index(drop=True))

print("\nTokenizing datasets (this may take a few minutes) ...")
train_tokenized = train_dataset.map(
    tokenize_function, batched=True, batch_size=512,
    remove_columns=["document", "summary"], desc="Tokenizing train"
)
val_tokenized = val_dataset.map(
    tokenize_function, batched=True, batch_size=512,
    remove_columns=["document", "summary"], desc="Tokenizing val"
)
test_tokenized = test_dataset.map(
    tokenize_function, batched=True, batch_size=512,
    remove_columns=["document", "summary"], desc="Tokenizing test"
)

train_tokenized.set_format("torch")
val_tokenized.set_format("torch")
test_tokenized.set_format("torch")

print("Tokenization complete!")
print(f"Train tokenized : {len(train_tokenized)} rows")
print(f"Val   tokenized : {len(val_tokenized)} rows")
print(f"Test  tokenized : {len(test_tokenized)} rows")


# ─────────────────────────────────────────
# CELL 6 — ROUGE Metric Function
# ─────────────────────────────────────────

from rouge_score import rouge_scorer as rs

scorer = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

def compute_rouge(eval_pred):
    """Called by Trainer after each epoch to compute ROUGE scores."""
    predictions, labels = eval_pred

    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    # Replace -100 (padding) before decoding
    labels        = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds  = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]

    scores = [scorer.score(ref, pred) for ref, pred in zip(decoded_labels, decoded_preds)]

    result = {
        "rouge1": np.mean([s["rouge1"].fmeasure for s in scores]),
        "rouge2": np.mean([s["rouge2"].fmeasure for s in scores]),
        "rougeL": np.mean([s["rougeL"].fmeasure for s in scores]),
    }
    return {k: round(v, 4) for k, v in result.items()}

print("ROUGE metric function ready.")


# ─────────────────────────────────────────
# CELL 7 — Fine-Tune with Seq2SeqTrainer
# ─────────────────────────────────────────

from transformers import (
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    model=model,
    padding=True,
    pad_to_multiple_of=8    # efficient for GPU tensor cores
)

training_args = Seq2SeqTrainingArguments(
    output_dir                  = OUTPUT_DIR,
    num_train_epochs            = EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    warmup_steps                = 500,
    weight_decay                = 0.01,
    logging_dir                 = f"{OUTPUT_DIR}/logs",
    logging_steps               = 200,
    evaluation_strategy         = "epoch",          # evaluate after every epoch
    save_strategy               = "epoch",
    save_total_limit            = 2,                 # keep only best 2 checkpoints
    predict_with_generate       = True,              # needed for ROUGE during eval
    generation_max_length       = MAX_TARGET,
    generation_num_beams        = 4,                 # beam search
    fp16                        = True,              # mixed precision → faster
    load_best_model_at_end      = True,
    metric_for_best_model       = "rougeL",          # pick best checkpoint by ROUGE-L
    greater_is_better           = True,
    report_to                   = "none",            # disable wandb
    dataloader_num_workers      = 2,
)

trainer = Seq2SeqTrainer(
    model           = model,
    args            = training_args,
    train_dataset   = train_tokenized,
    eval_dataset    = val_tokenized,
    tokenizer       = tokenizer,
    data_collator   = data_collator,
    compute_metrics = compute_rouge,
)

print("Trainer configured! Starting training ...")
print(f"Training on {len(train_tokenized)} examples for {EPOCHS} epochs")
print(f"Batch size : {BATCH_SIZE}  |  Max input : {MAX_INPUT} tokens  |  Max output : {MAX_TARGET} tokens")
print("=" * 60)

train_result = trainer.train()

print("\nTraining complete!")
print(f"Total time       : {train_result.metrics['train_runtime']:.0f}s")
print(f"Samples / second : {train_result.metrics['train_samples_per_second']:.2f}")


# ─────────────────────────────────────────
# CELL 8 — Evaluate on Test Set (ROUGE for Paper)
# ─────────────────────────────────────────

print("Running evaluation on test set ...")

test_results = trainer.predict(
    test_dataset   = test_tokenized,
    max_new_tokens = MAX_TARGET,
    num_beams      = 4
)

decoded_preds = tokenizer.batch_decode(test_results.predictions, skip_special_tokens=True)

label_ids = np.where(
    test_results.label_ids != -100,
    test_results.label_ids,
    tokenizer.pad_token_id
)
decoded_labels = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

decoded_preds  = [p.strip() for p in decoded_preds]
decoded_labels = [l.strip() for l in decoded_labels]

all_scores = [scorer.score(ref, pred) for ref, pred in zip(decoded_labels, decoded_preds)]

rouge1 = np.mean([s["rouge1"].fmeasure for s in all_scores])
rouge2 = np.mean([s["rouge2"].fmeasure for s in all_scores])
rougeL = np.mean([s["rougeL"].fmeasure for s in all_scores])

print("\n" + "=" * 50)
print("      FINAL TEST SET ROUGE SCORES")
print("=" * 50)
print(f"  ROUGE-1 : {rouge1:.4f}  ({rouge1 * 100:.2f}%)")
print(f"  ROUGE-2 : {rouge2:.4f}  ({rouge2 * 100:.2f}%)")
print(f"  ROUGE-L : {rougeL:.4f}  ({rougeL * 100:.2f}%)")
print("=" * 50)
print("(Use these numbers in your research paper Table)")

print("\n=== SAMPLE PREDICTIONS ===")
for i in range(5):
    print(f"\n--- Example {i + 1} ---")
    print(f"REFERENCE : {decoded_labels[i][:200]}")
    print(f"PREDICTED : {decoded_preds[i][:200]}")
    print(f"ROUGE-L   : {all_scores[i]['rougeL'].fmeasure:.4f}")


# ─────────────────────────────────────────
# CELL 9 — Save Model to Google Drive
# ─────────────────────────────────────────

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

results_path = f"{OUTPUT_DIR}/rouge_results.txt"
with open(results_path, "w") as f:
    f.write("Konkani Abstract Summarizer — IndicBART Fine-Tuning Results\n")
    f.write("=" * 60 + "\n")
    f.write(f"Model          : {MODEL_NAME}\n")
    f.write(f"Training rows  : {len(train_tokenized)}\n")
    f.write(f"Val rows       : {len(val_tokenized)}\n")
    f.write(f"Test rows      : {len(test_tokenized)}\n")
    f.write(f"Epochs         : {EPOCHS}\n")
    f.write(f"Batch size     : {BATCH_SIZE}\n")
    f.write(f"Max input len  : {MAX_INPUT}\n")
    f.write(f"Max target len : {MAX_TARGET}\n")
    f.write("\nROUGE SCORES (Test Set):\n")
    f.write(f"  ROUGE-1 : {rouge1:.4f}\n")
    f.write(f"  ROUGE-2 : {rouge2:.4f}\n")
    f.write(f"  ROUGE-L : {rougeL:.4f}\n")

print(f"Model saved   : {OUTPUT_DIR}")
print(f"Results saved : {results_path}")


# ─────────────────────────────────────────
# CELL 10 — Inference: Use as Abstract Summarizer
# ─────────────────────────────────────────

def summarize_konkani(text, max_length=128, num_beams=4):
    """
    Generate an abstractive summary of a Konkani text.

    Args:
        text       : Input Konkani document (string)
        max_length : Maximum summary length in tokens (default 128)
        num_beams  : Beam search width — higher = better quality but slower

    Returns:
        Generated summary string
    """
    tokenizer.src_lang = KONKANI_LANG_CODE

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=MAX_INPUT,
        truncation=True
    ).to(device)

    summary_ids = model.generate(
        inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=max_length,
        num_beams=num_beams,
        early_stopping=True,
        forced_bos_token_id=tokenizer.lang_code_to_id[KONKANI_LANG_CODE]
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


# ── Quick test ──
sample_doc = test_df["document"].iloc[0]
reference  = test_df["summary"].iloc[0]

print("INPUT DOCUMENT (first 400 chars):")
print(sample_doc[:400])
print("\nREFERENCE SUMMARY:")
print(reference[:300])
print("\nGENERATED SUMMARY:")
generated = summarize_konkani(sample_doc)
print(generated)

single = scorer.score(reference, generated)
print(f"\nROUGE-1 : {single['rouge1'].fmeasure:.4f}")
print(f"ROUGE-2 : {single['rouge2'].fmeasure:.4f}")
print(f"ROUGE-L : {single['rougeL'].fmeasure:.4f}")


# ─────────────────────────────────────────
# CELL 11 — Reload Saved Model (New Session)
# ─────────────────────────────────────────
# Run ONLY when you want to reload in a fresh Colab session

"""
from transformers import MBartForConditionalGeneration, AutoTokenizer
import torch

SAVED_MODEL_PATH = "/content/drive/MyDrive/indicbart-konkani-summarizer"

tokenizer = AutoTokenizer.from_pretrained(
    SAVED_MODEL_PATH,
    do_lower_case=False,
    use_fast=False,
    keep_accents=True
)
model  = MBartForConditionalGeneration.from_pretrained(SAVED_MODEL_PATH)
device = "cuda" if torch.cuda.is_available() else "cpu"
model  = model.to(device)

print("Model reloaded successfully!")
# Now call summarize_konkani() as normal
"""