\
"""Training, EDA, preprocessing, and evaluation script.

Run from the project root:
    python -m src.train_model
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.preprocessing import preprocess_text, preprocessing_steps

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = ROOT_DIR / "models"

DATASET_PATH = DATASET_DIR / "persona5_royal_steam_sentiment_balanced_minimal.csv"
CLEANED_DATASET_PATH = DATASET_DIR / "cleaned_reviews.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    DATASET_DIR.mkdir(exist_ok=True)


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        csv_files = sorted(DATASET_DIR.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError("Tidak ada file CSV di folder dataset/.")
        dataset_path = csv_files[0]
    else:
        dataset_path = DATASET_PATH

    df = pd.read_csv(dataset_path)

    required_columns = {"review_text", "sentiment_label"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    df = df[["review_text", "sentiment_label"]].copy()
    df["review_text"] = df["review_text"].astype(str)
    df["sentiment_label"] = df["sentiment_label"].astype(str).str.lower().str.strip()
    df = df[df["review_text"].str.strip().ne("")]
    df = df[df["sentiment_label"].isin(["positive", "negative"])]
    df = df.drop_duplicates(subset=["review_text"]).reset_index(drop=True)
    return df


def save_class_distribution(df: pd.DataFrame) -> None:
    counts = df["sentiment_label"].value_counts().sort_index()
    plt.figure(figsize=(7, 5))
    counts.plot(kind="bar")
    plt.title("Distribusi Kelas Sentimen")
    plt.xlabel("Label Sentimen")
    plt.ylabel("Jumlah Review")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=200)
    plt.close()


def save_length_histogram(df: pd.DataFrame) -> None:
    lengths = df["review_text"].str.split().str.len()
    plt.figure(figsize=(8, 5))
    plt.hist(lengths, bins=30)
    plt.title("Histogram Panjang Dokumen")
    plt.xlabel("Jumlah Kata per Review")
    plt.ylabel("Frekuensi")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "document_length_histogram.png", dpi=200)
    plt.close()


def save_top_words(df: pd.DataFrame) -> None:
    all_words = " ".join(df["clean_text"].dropna().astype(str)).split()
    if not all_words:
        return
    word_counts = pd.Series(all_words).value_counts().head(20).sort_values()
    plt.figure(figsize=(9, 7))
    word_counts.plot(kind="barh")
    plt.title("Top 20 Kata Paling Sering Muncul")
    plt.xlabel("Frekuensi")
    plt.ylabel("Kata")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top20_words.png", dpi=200)
    plt.close()


def save_wordcloud(df: pd.DataFrame) -> None:
    text = " ".join(df["clean_text"].dropna().astype(str))
    if not text.strip():
        return
    wordcloud = WordCloud(width=1400, height=800, background_color="white").generate(text)
    plt.figure(figsize=(12, 7))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud Review Persona 5 Royal")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "wordcloud.png", dpi=200)
    plt.close()


def run_eda(df: pd.DataFrame) -> None:
    save_class_distribution(df)
    save_length_histogram(df)
    save_top_words(df)
    save_wordcloud(df)

    summary = {
        "jumlah_dokumen": int(len(df)),
        "jumlah_atribut": int(df.shape[1]),
        "missing_value": df.isna().sum().to_dict(),
        "distribusi_kelas": df["sentiment_label"].value_counts().to_dict(),
        "rata_rata_panjang_review_kata": float(df["review_text"].str.split().str.len().mean()),
        "median_panjang_review_kata": float(df["review_text"].str.split().str.len().median()),
    }
    with open(OUTPUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)


def build_models() -> Dict[str, Pipeline]:
    tfidf = TfidfVectorizer(
        max_features=7000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )

    return {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", tfidf),
            ("model", MultinomialNB(alpha=1.0)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=7000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ("model", LogisticRegression(max_iter=1200, C=1.0, solver="liblinear", random_state=RANDOM_STATE)),
        ]),
        "Support Vector Machine": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=7000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ("model", SVC(kernel="linear", C=1.0, probability=True, random_state=RANDOM_STATE)),
        ]),
    }


def evaluate_model(name: str, model: Pipeline, X_test, y_test) -> Tuple[dict, np.ndarray]:
    y_pred = model.predict(X_test)
    result = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    safe_name = name.lower().replace(" ", "_").replace("/", "_")
    with open(OUTPUT_DIR / f"classification_report_{safe_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_test, y_pred, labels=["negative", "positive"])
    return result, cm


def save_best_confusion_matrix(cm: np.ndarray, best_name: str) -> None:
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["negative", "positive"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, values_format="d", colorbar=False)
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_best.png", dpi=200)
    plt.close()


def save_preprocessing_examples(df: pd.DataFrame) -> None:
    examples = []
    sample_df = df.groupby("sentiment_label", group_keys=False).head(3)
    for _, row in sample_df.iterrows():
        steps = preprocessing_steps(row["review_text"])
        examples.append({
            "label": row["sentiment_label"],
            "original_text": steps["original_text"],
            "case_folding": steps["case_folding"],
            "cleaning_text": steps["cleaning_text"],
            "tokenization": " | ".join(steps["tokenization"][:40]),
            "stopword_removal": " | ".join(steps["stopword_removal"][:40]),
            "stemming": " | ".join(steps["stemming"][:40]),
            "final_text": steps["final_text"],
        })
    pd.DataFrame(examples).to_csv(OUTPUT_DIR / "preprocessing_examples.csv", index=False)


def main() -> None:
    ensure_dirs()
    print("[1/6] Load dataset...")
    df = load_dataset()

    print("[2/6] Preprocessing text...")
    df["clean_text"] = df["review_text"].apply(preprocess_text)
    df["word_count"] = df["review_text"].str.split().str.len()
    df["clean_word_count"] = df["clean_text"].str.split().str.len()
    df.to_csv(CLEANED_DATASET_PATH, index=False)
    save_preprocessing_examples(df)

    print("[3/6] Generate EDA outputs...")
    run_eda(df)

    print("[4/6] Split data...")
    X = df["clean_text"]
    y = df["sentiment_label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("[5/6] Train and evaluate models...")
    models = build_models()
    results = []
    confusion_matrices = {}
    fitted_models = {}

    for name, model in models.items():
        print(f"  - Training {name}...")
        model.fit(X_train, y_train)
        result, cm = evaluate_model(name, model, X_test, y_test)
        results.append(result)
        confusion_matrices[name] = cm
        fitted_models[name] = model

    comparison_df = pd.DataFrame(results).sort_values(by="f1_weighted", ascending=False).reset_index(drop=True)
    comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_name = comparison_df.iloc[0]["model"]
    best_model = fitted_models[best_name]
    save_best_confusion_matrix(confusion_matrices[best_name], best_name)

    print("[6/6] Save best model...")
    joblib.dump(best_model, MODEL_DIR / "best_model.pkl")

    metadata = {
        "project_title": "Persona 5 Royal Steam Review Sentiment Analysis",
        "topic": "Sentiment Analysis",
        "dataset_total": int(len(df)),
        "class_distribution": df["sentiment_label"].value_counts().to_dict(),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "text_representation": "TF-IDF unigram + bigram",
        "models_trained": list(models.keys()),
        "best_model": best_name,
        "best_metrics": comparison_df.iloc[0].to_dict(),
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print("\nTraining selesai.")
    print("Model terbaik:", best_name)
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
