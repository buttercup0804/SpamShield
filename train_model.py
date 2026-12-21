"""
train_model.py
--------------
Trains and compares two SMS spam detection models using TF-IDF features:
  1. Multinomial Naive Bayes
  2. Logistic Regression

Saves:
  - models/naive_bayes_model.joblib
  - models/logistic_regression_model.joblib
  - models/best_model.joblib
  - models/metrics.json (evaluation scores, curves, top words, dataset summary)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from prepare_data import OUTPUT_CSV as DATA_CSV, build_csv

MODELS_DIR = Path(__file__).parent / "models"
RANDOM_STATE = 42


def make_tfidf_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectorizer tuned for short SMS messages."""
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),   # single words + short 2-word phrases like "free entry"
        min_df=2,             # ignore ultra-rare typos seen only once
        max_features=10000,   # keep the vocabulary clean and fast
        sublinear_tf=True,    # dampen repeated words in a single message
    )


def compute_dataset_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    """Compute summary stats and top words for the Dataset Explorer tab."""
    df_stats = raw_df.copy()
    df_stats["char_len"] = df_stats["message"].str.len()
    df_stats["word_count"] = df_stats["message"].str.split().str.len()

    ham_df = df_stats[df_stats["label"] == "ham"]
    spam_df = df_stats[df_stats["label"] == "spam"]

    def top_frequent_words(texts: pd.Series, top_n: int = 20) -> list[dict]:
        vec = CountVectorizer(stop_words="english", max_features=2000)
        matrix = vec.fit_transform(texts)
        counts = np.asarray(matrix.sum(axis=0)).ravel()
        vocab = vec.get_feature_names_out()
        top_idx = np.argsort(counts)[::-1][:top_n]
        return [
            {"word": str(vocab[i]), "count": int(counts[i])}
            for i in top_idx
        ]

    return {
        "raw_total": int(len(raw_df)),
        "unique_total": int(len(clean_df)),
        "duplicates_removed": int(len(raw_df) - len(clean_df)),
        "raw_ham_count": int((raw_df["label"] == "ham").sum()),
        "raw_spam_count": int((raw_df["label"] == "spam").sum()),
        "unique_ham_count": int((clean_df["label"] == "ham").sum()),
        "unique_spam_count": int((clean_df["label"] == "spam").sum()),
        "raw_spam_pct": round(float((raw_df["label"] == "spam").mean() * 100), 2),
        "unique_spam_pct": round(float((clean_df["label"] == "spam").mean() * 100), 2),
        "avg_char_len_ham": round(float(ham_df["char_len"].mean()), 1),
        "avg_char_len_spam": round(float(spam_df["char_len"].mean()), 1),
        "median_char_len_ham": round(float(ham_df["char_len"].median()), 1),
        "median_char_len_spam": round(float(spam_df["char_len"].median()), 1),
        "avg_word_count_ham": round(float(ham_df["word_count"].mean()), 1),
        "avg_word_count_spam": round(float(spam_df["word_count"].mean()), 1),
        "top_words_ham": top_frequent_words(ham_df["message"], top_n=20),
        "top_words_spam": top_frequent_words(spam_df["message"], top_n=20),
    }


def extract_top_model_words(pipeline: Pipeline, top_n: int = 20) -> dict:
    """Extract the most influential words/phrases pushing toward Spam or Ham."""
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = tfidf.get_feature_names_out()
    classes = list(clf.classes_)
    ham_idx = classes.index("ham")
    spam_idx = classes.index("spam")

    if hasattr(clf, "coef_"):
        scores = clf.coef_[0]
    else:
        scores = clf.feature_log_prob_[spam_idx] - clf.feature_log_prob_[ham_idx]

    spam_order = np.argsort(scores)[::-1][:top_n]
    ham_order = np.argsort(scores)[:top_n]

    return {
        "spam": [
            {"word": str(feature_names[i]), "score": round(float(scores[i]), 4)}
            for i in spam_order
        ],
        "ham": [
            {"word": str(feature_names[i]), "score": round(float(abs(scores[i])), 4)}
            for i in ham_order
        ],
    }


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
) -> dict:
    """Compute comprehensive test-set metrics and curve data for a pipeline."""
    y_pred = pipeline.predict(X_test)
    classes = list(pipeline.named_steps["clf"].classes_)
    spam_idx = classes.index("spam")
    y_prob = pipeline.predict_proba(X_test)[:, spam_idx]
    y_true_bin = (y_test == "spam").astype(int).to_numpy()

    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    report = classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        target_names=["ham", "spam"],
        output_dict=True,
    )

    fpr, tpr, _ = roc_curve(y_true_bin, y_prob)
    pr_precision, pr_recall, _ = precision_recall_curve(y_true_bin, y_prob)

    return {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, pos_label="spam")), 4),
        "recall": round(float(recall_score(y_test, y_pred, pos_label="spam")), 4),
        "f1": round(float(f1_score(y_test, y_pred, pos_label="spam")), 4),
        "roc_auc": round(float(roc_auc_score(y_true_bin, y_prob)), 4),
        "avg_precision": round(float(average_precision_score(y_true_bin, y_prob)), 4),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]] for labels [ham, spam]
        "classification_report": report,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
        "pr_curve": {
            "precision": [round(float(x), 4) for x in pr_precision],
            "recall": [round(float(x), 4) for x in pr_recall],
        },
        "vocab_size": int(len(pipeline.named_steps["tfidf"].get_feature_names_out())),
        "top_words": extract_top_model_words(pipeline, top_n=20),
    }


def main() -> None:
    if not DATA_CSV.exists():
        print("data/sms_spam.csv not found. Running prepare_data.py first...")
        build_csv(remove_zip=True)

    raw_df = pd.read_csv(DATA_CSV)
    raw_df["label"] = raw_df["label"].astype(str).str.strip().str.lower()
    raw_df["message"] = raw_df["message"].astype(str).str.strip()
    raw_df = raw_df[raw_df["label"].isin(["ham", "spam"]) & (raw_df["message"] != "")].reset_index(drop=True)

    # Remove exact duplicate (label, message) pairs BEFORE splitting.
    # Why? So the exact same SMS doesn't appear in both training and test sets!
    clean_df = raw_df.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)
    duplicates_removed = len(raw_df) - len(clean_df)
    print(f"Loaded {len(raw_df):,} rows ({duplicates_removed:,} exact duplicates removed before training -> {len(clean_df):,} unique messages).")

    X = clean_df["message"]
    y = clean_df["label"]

    # Stratified split keeps the same Ham/Spam ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    # Build two scikit-learn Pipelines (TF-IDF + Classifier)
    models = {
        "naive_bayes": (
            "Naive Bayes",
            Pipeline(
                [
                    ("tfidf", make_tfidf_vectorizer()),
                    ("clf", MultinomialNB(alpha=0.2)),
                ]
            ),
        ),
        "logistic_regression": (
            "Logistic Regression",
            Pipeline(
                [
                    ("tfidf", make_tfidf_vectorizer()),
                    (
                        "clf",
                        LogisticRegression(
                            C=5.0,
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    for key, (display_name, pipeline) in models.items():
        print(f"\nTraining {display_name}...")
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(display_name, pipeline, X_test, y_test)
        results[key] = metrics

        model_path = MODELS_DIR / f"{key}_model.joblib"
        joblib.dump(pipeline, model_path)
        print(
            f"  Accuracy : {metrics['accuracy'] * 100:.2f}%\n"
            f"  Precision: {metrics['precision'] * 100:.2f}%\n"
            f"  Recall   : {metrics['recall'] * 100:.2f}%\n"
            f"  F1-Score : {metrics['f1'] * 100:.2f}%\n"
            f"  ROC-AUC  : {metrics['roc_auc']:.4f}\n"
            f"  Saved to : {model_path}"
        )

    # Pick the winner by F1-Score (tie-break by ROC-AUC)
    best_key = max(
        results.keys(),
        key=lambda k: (results[k]["f1"], results[k]["roc_auc"]),
    )
    best_display_name = results[best_key]["name"]
    best_pipeline = models[best_key][1]
    best_model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)

    payload = {
        "best_model_key": best_key,
        "best_model_name": best_display_name,
        "selection_metric": "F1-Score (spam class)",
        "split_info": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "test_ham_count": int((y_test == "ham").sum()),
            "test_spam_count": int((y_test == "spam").sum()),
            "test_fraction": 0.20,
            "random_state": RANDOM_STATE,
        },
        "dataset_summary": compute_dataset_summary(raw_df, clean_df),
        "models": results,
    }

    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nWinner: {best_display_name} (F1 = {results[best_key]['f1'] * 100:.2f}%)")
    print(f"Saved best model to {best_model_path}")
    print(f"Saved evaluation metrics to {metrics_path}")


if __name__ == "__main__":
    main()
