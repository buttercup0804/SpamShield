"""
explain.py
----------
Helper functions for turning a scikit-learn TF-IDF text pipeline prediction
into beginner-friendly explanations: predicted label, confidence score,
per-word contributions, and highlighted HTML message tokens.
"""

from html import escape
import re
from typing import Any
import numpy as np


def explain_prediction(pipeline: Any, text: str, top_k: int = 10) -> dict[str, Any]:
    """
    Run prediction on a single SMS message and explain which words pushed
    the decision toward Spam (+) or Ham (-).

    Works with pipelines containing:
      - step 'tfidf': TfidfVectorizer
      - step 'clf': MultinomialNB or LogisticRegression
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Please enter a non-empty SMS message.")

    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    vec = tfidf.transform([clean_text])
    probs = clf.predict_proba(vec)[0]
    classes = list(clf.classes_)

    ham_idx = classes.index("ham")
    spam_idx = classes.index("spam")
    ham_prob = float(probs[ham_idx])
    spam_prob = float(probs[spam_idx])

    predicted_label = "spam" if spam_prob >= 0.5 else "ham"
    confidence = max(ham_prob, spam_prob)

    # Calculate each active word/phrase's contribution toward Spam (+) vs Ham (-)
    feature_names = tfidf.get_feature_names_out()
    row = vec.tocoo()

    if hasattr(clf, "coef_"):
        # Logistic Regression: exact additive log-odds contribution per feature
        weights = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):
        # Multinomial Naive Bayes: exact log-likelihood ratio per feature
        weights = clf.feature_log_prob_[spam_idx] - clf.feature_log_prob_[ham_idx]
    else:
        weights = np.zeros(len(feature_names))

    contributions = []
    for col_idx, tfidf_value in zip(row.col, row.data):
        score = float(tfidf_value * weights[col_idx])
        if abs(score) > 1e-6:
            contributions.append(
                {
                    "word": str(feature_names[col_idx]),
                    "tfidf": round(float(tfidf_value), 4),
                    "weight": round(float(weights[col_idx]), 4),
                    "score": round(score, 4),
                    "pushes_toward": "spam" if score > 0 else "ham",
                }
            )

    contributions.sort(key=lambda item: abs(item["score"]), reverse=True)
    top_contributions = contributions[:top_k]

    spam_words = [c for c in contributions if c["score"] > 0][:top_k]
    ham_words = [c for c in contributions if c["score"] < 0][:top_k]

    return {
        "prediction": predicted_label,
        "confidence": confidence,
        "ham_probability": ham_prob,
        "spam_probability": spam_prob,
        "contributions": top_contributions,
        "all_contributions": contributions,
        "spam_words": spam_words,
        "ham_words": ham_words,
        "matched_feature_count": len(contributions),
    }


def highlight_message_html(text: str, contributions: list[dict[str, Any]]) -> str:
    """
    Build safe HTML showing the user's message with words highlighted by
    whether they pushed the model toward Spam (red) or Ham (green).
    """
    # Map single-word tokens to their strongest contribution score
    word_scores: dict[str, float] = {}
    for item in contributions:
        term = item["word"].lower()
        score = item["score"]
        for part in term.split():
            if part not in word_scores or abs(score) > abs(word_scores[part]):
                word_scores[part] = score

    max_abs = max((abs(s) for s in word_scores.values()), default=1.0) or 1.0

    tokens = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", text)
    rendered_parts = []

    for tok in tokens:
        lower_tok = tok.lower()
        if lower_tok in word_scores and tok.isalnum():
            score = word_scores[lower_tok]
            intensity = min(0.18 + 0.42 * (abs(score) / max_abs), 0.60)
            if score > 0:
                bg = f"rgba(239, 68, 68, {intensity:.2f})"
                border = "rgba(239, 68, 68, 0.70)"
                direction = "Spam"
            else:
                bg = f"rgba(16, 185, 129, {intensity:.2f})"
                border = "rgba(16, 185, 129, 0.70)"
                direction = "Ham"

            title = f"{tok}: pushes toward {direction} (score {score:+.3f})"
            rendered_parts.append(
                f'<span title="{escape(title)}" style="'
                f"background:{bg};border-bottom:2px solid {border};"
                f'border-radius:4px;padding:1px 4px;margin:0 1px;font-weight:600;">'
                f"{escape(tok)}</span>"
            )
        else:
            rendered_parts.append(escape(tok).replace("\n", "<br>"))

    return (
        '<div style="line-height:1.85;font-size:1.03rem;padding:14px 16px;'
        'border-radius:10px;border:1px solid rgba(128,128,128,0.28);'
        'background:rgba(128,128,128,0.06);">'
        + "".join(rendered_parts)
        + "</div>"
    )
