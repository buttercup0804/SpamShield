"""
app.py
------
SpamShield AI — Beginner-friendly SMS Spam Detection Dashboard
built with Python, Streamlit, and scikit-learn.

Run with:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from explain import explain_prediction, highlight_message_html

BASE_DIR = Path(__file__).parent
DATA_CSV = BASE_DIR / "data" / "sms_spam.csv"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Consistent visual palette
COLOR_HAM = "#10B981"     # Emerald green for legitimate messages
COLOR_SPAM = "#EF4444"    # Coral red for spam messages
COLOR_NB = "#7C3AED"      # Violet for Naive Bayes
COLOR_LR = "#2563EB"      # Royal blue for Logistic Regression
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#64748B"
GRID_COLOR = "#E2E8F0"

SAMPLE_MESSAGES = {
    "Spam 1 (Prize)": (
        "WINNER!! As a valued network customer you have been selected to receive "
        "a £900 prize reward! To claim call 09061701461. Valid 12 hours only."
    ),
    "Spam 2 (Free Offer)": (
        "FREE entry into our weekly cash draw! Text WIN to 87066 now for a chance "
        "to claim £1000. Standard SMS rates apply. Reply STOP to unsubscribe."
    ),
    "Ham 1 (Friend)": (
        "Hey, are we still meeting for coffee after class today? "
        "Let me know when you're free!"
    ),
    "Ham 2 (Family)": (
        "I just got home safely. Can you pick up some milk and bread on your way back?"
    ),
}

# Set crisp global Matplotlib styling
sns.set_theme(style="whitegrid")
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": TEXT_DARK,
        "text.color": TEXT_DARK,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.size": 10,
    }
)


st.set_page_config(
    page_title="SpamShield AI | SMS Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply subtle, theme-safe visual polish."""
    st.markdown(
        """
        <style>
        .hero-box {
            padding: 1.35rem 1.6rem;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(124, 58, 237, 0.14));
            border: 1px solid rgba(99, 102, 241, 0.28);
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            margin: 0.35rem 0 0 0;
            font-size: 1rem;
            opacity: 0.88;
        }
        .verdict-spam {
            padding: 1.15rem 1.35rem;
            border-radius: 14px;
            background: rgba(239, 68, 68, 0.12);
            border: 2px solid rgba(239, 68, 68, 0.55);
            margin-bottom: 0.75rem;
        }
        .verdict-ham {
            padding: 1.15rem 1.35rem;
            border-radius: 14px;
            background: rgba(16, 185, 129, 0.12);
            border: 2px solid rgba(16, 185, 129, 0.55);
            margin-bottom: 0.75rem;
        }
        .verdict-title {
            font-size: 1.5rem;
            font-weight: 800;
            margin: 0;
        }
        .verdict-sub {
            margin: 0.25rem 0 0 0;
            font-size: 0.96rem;
            opacity: 0.9;
        }
        .winner-banner {
            padding: 0.95rem 1.25rem;
            border-radius: 12px;
            background: rgba(37, 99, 235, 0.10);
            border: 1px solid rgba(37, 99, 235, 0.38);
            margin-bottom: 1rem;
        }
        .step-card {
            padding: 1rem 1.1rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: rgba(128, 128, 128, 0.05);
            height: 100%;
        }
        .step-num {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 2px 8px;
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.16);
            margin-bottom: 0.45rem;
        }
        .small-muted {
            font-size: 0.85rem;
            opacity: 0.78;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained models...")
def load_models() -> dict:
    return {
        "naive_bayes": joblib.load(MODELS_DIR / "naive_bayes_model.joblib"),
        "logistic_regression": joblib.load(MODELS_DIR / "logistic_regression_model.joblib"),
        "best": joblib.load(MODELS_DIR / "best_model.joblib"),
    }


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df["char_len"] = df["message"].str.len()
    df["word_count"] = df["message"].str.split().str.len()
    return df


def style_axes(ax: plt.Axes) -> None:
    """Clean top/right spines for a modern chart look."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")


def plot_word_contributions(contributions: list[dict], model_name: str) -> plt.Figure:
    """Plot diverging horizontal bars for words pushing toward Spam (+) or Ham (-)."""
    items = sorted(contributions, key=lambda d: d["score"])
    words = [d["word"] for d in items]
    scores = [d["score"] for d in items]
    colors = [COLOR_SPAM if s > 0 else COLOR_HAM for s in scores]

    fig_h = max(3.0, 0.40 * len(words) + 1.0)
    fig, ax = plt.subplots(figsize=(7.2, fig_h))
    bars = ax.barh(words, scores, color=colors, edgecolor="none", height=0.65)
    ax.axvline(0, color="#334155", linewidth=1.0)
    ax.set_xlabel("Contribution Score  (← Ham / Legitimate  |  Spam →)", fontsize=10)
    ax.set_title(f"Top Words Driving This Prediction ({model_name})", fontweight="bold", pad=10)
    ax.grid(axis="x", alpha=0.6)
    ax.grid(axis="y", visible=False)
    style_axes(ax)

    pad = (max(abs(s) for s in scores) if scores else 1.0) * 0.03
    for bar, score in zip(bars, scores):
        ha = "left" if score >= 0 else "right"
        offset = pad if score >= 0 else -pad
        ax.text(
            score + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{score:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            color=TEXT_DARK,
        )

    xlim = max(abs(s) for s in scores) if scores else 1.0
    ax.set_xlim(-xlim * 1.28, xlim * 1.28)
    fig.tight_layout()
    return fig


def plot_class_distribution(ham_count: int, spam_count: int) -> plt.Figure:
    """Bar chart showing counts and percentages of Ham vs Spam messages."""
    total = ham_count + spam_count
    labels = ["Ham\n(Legitimate)", "Spam\n(Unwanted)"]
    counts = [ham_count, spam_count]
    colors = [COLOR_HAM, COLOR_SPAM]

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    bars = ax.bar(labels, counts, color=colors, width=0.55)
    ax.set_title("Message Class Distribution", fontweight="bold", pad=12)
    ax.set_ylabel("Number of Messages")
    ax.grid(axis="y", alpha=0.6)
    ax.grid(axis="x", visible=False)
    style_axes(ax)

    ax.set_ylim(0, max(counts) * 1.18)
    for bar, cnt in zip(bars, counts):
        pct = cnt / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + max(counts) * 0.025,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEXT_DARK,
        )

    fig.tight_layout()
    return fig


def plot_length_distribution(df: pd.DataFrame) -> plt.Figure:
    """Overlapping histogram of SMS character length for Ham vs Spam."""
    cap = int(np.percentile(df["char_len"], 99))
    clipped = df[df["char_len"] <= cap]

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.hist(
        clipped[clipped["label"] == "ham"]["char_len"],
        bins=35,
        alpha=0.60,
        color=COLOR_HAM,
        label="Ham (Legitimate)",
        density=True,
    )
    ax.hist(
        clipped[clipped["label"] == "spam"]["char_len"],
        bins=35,
        alpha=0.65,
        color=COLOR_SPAM,
        label="Spam",
        density=True,
    )
    ax.set_title("Message Length Distribution (Characters)", fontweight="bold", pad=12)
    ax.set_xlabel(f"Character Length (shown up to 99th percentile: {cap} chars)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR)
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_top_words_bar(items: list[dict], title: str, color: str, xlabel: str) -> plt.Figure:
    """Horizontal bar chart for top frequent or influential words."""
    words = [d["word"] for d in items][::-1]
    values = [d.get("count", d.get("score", 0)) for d in items][::-1]

    fig_h = max(3.6, 0.30 * len(words) + 1.0)
    fig, ax = plt.subplots(figsize=(6.0, fig_h))
    bars = ax.barh(words, values, color=color, alpha=0.90, height=0.7)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.6)
    ax.grid(axis="y", visible=False)
    style_axes(ax)

    max_v = max(values) if values else 1
    ax.set_xlim(0, max_v * 1.18)
    for bar, val in zip(bars, values):
        fmt = f"{int(val):,}" if isinstance(val, int) else f"{val:.2f}"
        ax.text(
            val + max_v * 0.02,
            bar.get_y() + bar.get_height() / 2,
            fmt,
            va="center",
            fontsize=8.5,
            color=TEXT_DARK,
        )

    fig.tight_layout()
    return fig


def plot_model_comparison_bars(nb_metrics: dict, lr_metrics: dict) -> plt.Figure:
    """Grouped bar chart comparing Naive Bayes and Logistic Regression."""
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    nb_vals = [nb_metrics[k] * 100 for k in metric_keys]
    lr_vals = [lr_metrics[k] * 100 for k in metric_keys]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    b1 = ax.bar(x - width / 2, nb_vals, width, label="Naive Bayes", color=COLOR_NB)
    b2 = ax.bar(x + width / 2, lr_vals, width, label="Logistic Regression", color=COLOR_LR)

    ax.set_title("Naive Bayes vs Logistic Regression — Test Set Scores (%)", fontweight="bold", pad=12)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ymin = max(0, min(nb_vals + lr_vals) - 10)
    ax.set_ylim(ymin, 103.5)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, loc="lower right")
    ax.grid(axis="y", alpha=0.6)
    ax.grid(axis="x", visible=False)
    style_axes(ax)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=TEXT_DARK,
                fontweight="bold",
            )

    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm_list: list[list[int]], title: str, cmap: str) -> plt.Figure:
    """Plot a readable confusion matrix with plain-English cell descriptions."""
    cm = np.array(cm_list)
    cell_names = [
        ["True Ham\n(Correct)", "False Alarm\n(Ham as Spam)"],
        ["Missed Spam\n(Spam as Ham)", "Caught Spam\n(Correct)"],
    ]
    annot = np.empty_like(cm, dtype=object)
    for r in range(2):
        for c in range(2):
            annot[r, c] = f"{cm[r, c]:,}\n{cell_names[r][c]}"

    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=cmap,
        cbar=False,
        xticklabels=["Predicted Ham", "Predicted Spam"],
        yticklabels=["Actual Ham", "Actual Spam"],
        linewidths=1.2,
        linecolor="#FFFFFF",
        annot_kws={"size": 9.5, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(title, fontweight="bold", pad=10)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


def plot_roc_curves(nb_metrics: dict, lr_metrics: dict) -> plt.Figure:
    """Combined ROC curve comparing both models against random guessing."""
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    ax.plot(
        nb_metrics["roc_curve"]["fpr"],
        nb_metrics["roc_curve"]["tpr"],
        color=COLOR_NB,
        linewidth=2.3,
        label=f"Naive Bayes (AUC = {nb_metrics['roc_auc']:.4f})",
    )
    ax.plot(
        lr_metrics["roc_curve"]["fpr"],
        lr_metrics["roc_curve"]["tpr"],
        color=COLOR_LR,
        linewidth=2.3,
        label=f"Logistic Regression (AUC = {lr_metrics['roc_auc']:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.2, label="Random Guess (0.50)")
    ax.set_title("ROC Curve Comparison", fontweight="bold", pad=10)
    ax.set_xlabel("False Positive Rate (False Alarms)")
    ax.set_ylabel("True Positive Rate (Spam Caught)")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, loc="lower right")
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_pr_curves(nb_metrics: dict, lr_metrics: dict) -> plt.Figure:
    """Combined Precision-Recall curve (especially useful for imbalanced spam data)."""
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    ax.plot(
        nb_metrics["pr_curve"]["recall"],
        nb_metrics["pr_curve"]["precision"],
        color=COLOR_NB,
        linewidth=2.3,
        label=f"Naive Bayes (AP = {nb_metrics['avg_precision']:.4f})",
    )
    ax.plot(
        lr_metrics["pr_curve"]["recall"],
        lr_metrics["pr_curve"]["precision"],
        color=COLOR_LR,
        linewidth=2.3,
        label=f"Logistic Regression (AP = {lr_metrics['avg_precision']:.4f})",
    )
    ax.set_title("Precision-Recall Curve", fontweight="bold", pad=10)
    ax.set_xlabel("Recall (Share of Spam Caught)")
    ax.set_ylabel("Precision (When Flagged Spam, How Often Right)")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0.0, 1.02)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, loc="lower left")
    style_axes(ax)
    fig.tight_layout()
    return fig


def set_sample_message(text: str) -> None:
    st.session_state["sms_input"] = text
    st.session_state["analyzed_text"] = text


def clear_message() -> None:
    st.session_state["sms_input"] = ""
    st.session_state["analyzed_text"] = ""


def main() -> None:
    inject_custom_css()

    # Check that required dataset and trained model files exist
    missing_files = [
        p
        for p in [
            DATA_CSV,
            METRICS_PATH,
            MODELS_DIR / "naive_bayes_model.joblib",
            MODELS_DIR / "logistic_regression_model.joblib",
            MODELS_DIR / "best_model.joblib",
        ]
        if not p.exists()
    ]
    if missing_files:
        st.error(
            "Required data or model files are missing. Please run these commands first:\n\n"
            "`python prepare_data.py`\n\n`python train_model.py`"
        )
        st.stop()

    models = load_models()
    metrics = load_metrics()
    df = load_dataset()

    ds_summary = metrics["dataset_summary"]
    nb_metrics = metrics["models"]["naive_bayes"]
    lr_metrics = metrics["models"]["logistic_regression"]
    best_key = metrics["best_model_key"]
    best_name = metrics["best_model_name"]
    best_metrics = metrics["models"][best_key]

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("## 🛡️ SpamShield AI")
        st.caption("Beginner-friendly SMS spam detection powered by TF-IDF & scikit-learn.")
        st.divider()

        model_choice = st.radio(
            "Choose Active Model",
            options=[
                f"Auto — Best ({best_name})",
                "Naive Bayes",
                "Logistic Regression",
            ],
            index=0,
            help="Used for the main verdict, confidence meter, and important-word charts.",
        )

        if model_choice.startswith("Auto"):
            active_key = best_key
        elif model_choice == "Naive Bayes":
            active_key = "naive_bayes"
        else:
            active_key = "logistic_regression"

        active_pipeline = models[active_key]
        active_name = metrics["models"][active_key]["name"]

        st.divider()
        st.markdown("### Snapshot")
        st.metric("Raw SMS Messages", f"{ds_summary['raw_total']:,}")
        st.metric("Unique Messages Used", f"{ds_summary['unique_total']:,}")
        st.metric(
            f"Best Model ({best_name})",
            f"{best_metrics['f1'] * 100:.1f}% F1",
            delta=f"{best_metrics['accuracy'] * 100:.1f}% Accuracy",
            delta_color="off",
        )

        st.divider()
        st.markdown(
            """
            **Quick Legend**
            - **Ham** = Normal, legitimate SMS
            - **Spam** = Unwanted promo, scam, or phishing SMS
            """
        )

    # --- Hero Header ---
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">🛡️ SpamShield AI</div>
            <p class="hero-subtitle">
                Detect SMS spam instantly, inspect <strong>confidence &amp; important words</strong>,
                explore the UCI SMS Spam Collection, and compare <strong>Naive Bayes</strong> vs
                <strong>Logistic Regression</strong> (TF-IDF).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_dataset, tab_eval, tab_words = st.tabs(
        [
            "🔍 Predict Message",
            "📊 Dataset Explorer",
            "📈 Model Evaluation",
            "💡 Important Words & Guide",
        ]
    )

    # Initialize session state with a sample message so the app feels alive on first load
    if "sms_input" not in st.session_state:
        default_sample = SAMPLE_MESSAGES["Spam 1 (Prize)"]
        st.session_state["sms_input"] = default_sample
        st.session_state["analyzed_text"] = default_sample

    # =========================================================================
    # TAB 1: PREDICT MESSAGE
    # =========================================================================
    with tab_predict:
        st.markdown("### Test an SMS Message")
        st.write(
            "Type or paste any text message below, or click a quick example button to see how "
            f"**{active_name}** classifies it and which words mattered most."
        )

        btn_cols = st.columns(len(SAMPLE_MESSAGES))
        for col, (label, sample_text) in zip(btn_cols, SAMPLE_MESSAGES.items()):
            col.button(
                label,
                key=f"sample_{label}",
                width="stretch",
                on_click=set_sample_message,
                args=(sample_text,),
            )

        user_text = st.text_area(
            "SMS Message",
            key="sms_input",
            height=115,
            placeholder="Example: Congratulations! You won a free voucher. Call now to claim...",
        )

        action_col1, action_col2, _ = st.columns([1.4, 0.9, 4.0])
        analyze_clicked = action_col1.button("🔍 Analyze Message", type="primary", width="stretch")
        action_col2.button("Clear", width="stretch", on_click=clear_message)

        if analyze_clicked:
            st.session_state["analyzed_text"] = user_text.strip()

        target_text = st.session_state.get("analyzed_text", "").strip()

        if analyze_clicked and not target_text:
            st.warning("Please type or select an SMS message before clicking Analyze.")
        elif target_text:
            res = explain_prediction(active_pipeline, target_text, top_k=10)
            nb_res = explain_prediction(models["naive_bayes"], target_text, top_k=5)
            lr_res = explain_prediction(models["logistic_regression"], target_text, top_k=5)

            st.divider()

            is_spam = res["prediction"] == "spam"
            conf_pct = res["confidence"] * 100
            spam_pct = res["spam_probability"] * 100
            ham_pct = res["ham_probability"] * 100

            if is_spam:
                st.markdown(
                    f"""
                    <div class="verdict-spam">
                        <div class="verdict-title">🚨 SPAM DETECTED</div>
                        <p class="verdict-sub">
                            <strong>{active_name}</strong> is <strong>{conf_pct:.1f}% confident</strong>
                            that this message is unwanted spam.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-ham">
                        <div class="verdict-title">✅ LEGITIMATE (HAM)</div>
                        <p class="verdict-sub">
                            <strong>{active_name}</strong> is <strong>{conf_pct:.1f}% confident</strong>
                            that this message looks normal and safe.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            left_col, right_col = st.columns([1.05, 1.15], gap="large")

            with left_col:
                st.markdown("#### Confidence Breakdown")
                st.write(f"**Spam probability:** `{spam_pct:.1f}%`")
                st.progress(min(max(res["spam_probability"], 0.0), 1.0))

                st.write(f"**Ham (legitimate) probability:** `{ham_pct:.1f}%`")
                st.progress(min(max(res["ham_probability"], 0.0), 1.0))

                st.markdown("#### Both Models Side-by-Side")
                comp_df = pd.DataFrame(
                    [
                        {
                            "Model": "Naive Bayes",
                            "Prediction": "SPAM" if nb_res["prediction"] == "spam" else "HAM",
                            "Confidence": f"{nb_res['confidence'] * 100:.1f}%",
                            "Spam Prob.": f"{nb_res['spam_probability'] * 100:.1f}%",
                        },
                        {
                            "Model": "Logistic Regression",
                            "Prediction": "SPAM" if lr_res["prediction"] == "spam" else "HAM",
                            "Confidence": f"{lr_res['confidence'] * 100:.1f}%",
                            "Spam Prob.": f"{lr_res['spam_probability'] * 100:.1f}%",
                        },
                    ]
                )
                st.dataframe(comp_df, hide_index=True, width="stretch")

                if nb_res["prediction"] == lr_res["prediction"]:
                    st.caption("Both models agree on this message.")
                else:
                    st.caption(
                        "The two models disagree here — borderline messages are normal when "
                        "words appear in both spam and everyday texts."
                    )

            with right_col:
                st.markdown("#### Highlighted Words")
                st.markdown(
                    highlight_message_html(target_text, res["all_contributions"]),
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Red highlights pushed the score toward **Spam**. "
                    "Green highlights pushed the score toward **Ham**. Hover over a word to see its exact score."
                )

                if res["contributions"]:
                    fig_contrib = plot_word_contributions(res["contributions"], active_name)
                    st.pyplot(fig_contrib, width="stretch")
                    plt.close(fig_contrib)
                else:
                    st.info(
                        "None of the words in this message appeared in the model's training vocabulary, "
                        "so the prediction fell back to the dataset's baseline Ham/Spam ratio."
                    )

    # =========================================================================
    # TAB 2: DATASET EXPLORER
    # =========================================================================
    with tab_dataset:
        st.markdown("### UCI SMS Spam Collection Overview")
        st.write(
            "This dataset contains real text messages labeled as **ham** (normal) or **spam** (unwanted). "
            f"Before training, **{ds_summary['duplicates_removed']:,} exact duplicate rows** were removed "
            "so the same text never appears in both training and testing."
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Raw Rows", f"{ds_summary['raw_total']:,}")
        m2.metric("Unique Rows Used", f"{ds_summary['unique_total']:,}")
        m3.metric("Ham (Raw)", f"{ds_summary['raw_ham_count']:,}")
        m4.metric("Spam (Raw)", f"{ds_summary['raw_spam_count']:,}")
        m5.metric("Spam Share", f"{ds_summary['raw_spam_pct']:.1f}%")

        st.divider()
        c1, c2 = st.columns([1.0, 1.3], gap="large")
        with c1:
            fig_dist = plot_class_distribution(
                ds_summary["raw_ham_count"], ds_summary["raw_spam_count"]
            )
            st.pyplot(fig_dist, width="stretch")
            plt.close(fig_dist)
            st.caption(
                "Notice the dataset is **imbalanced**: ~87% of messages are Ham and only ~13% are Spam. "
                "That's why Accuracy alone can be misleading and why we also track Precision, Recall, and F1-Score."
            )

        with c2:
            fig_len = plot_length_distribution(df)
            st.pyplot(fig_len, width="stretch")
            plt.close(fig_len)
            st.caption(
                f"Spam messages are noticeably longer on average (**{ds_summary['avg_char_len_spam']} chars**) "
                f"than normal messages (**{ds_summary['avg_char_len_ham']} chars**)."
            )

        st.markdown("#### Length Summary by Label")
        len_table = pd.DataFrame(
            [
                {
                    "Class": "Ham (Legitimate)",
                    "Average Chars": ds_summary["avg_char_len_ham"],
                    "Median Chars": ds_summary["median_char_len_ham"],
                    "Average Words": ds_summary["avg_word_count_ham"],
                },
                {
                    "Class": "Spam",
                    "Average Chars": ds_summary["avg_char_len_spam"],
                    "Median Chars": ds_summary["median_char_len_spam"],
                    "Average Words": ds_summary["avg_word_count_spam"],
                },
            ]
        )
        st.dataframe(len_table, hide_index=True, width="stretch")

        st.divider()
        st.markdown("#### Most Common Words in the Dataset")
        w1, w2 = st.columns(2, gap="large")
        with w1:
            fig_spam_freq = plot_top_words_bar(
                ds_summary["top_words_spam"][:15],
                "Top 15 Words in Spam Messages",
                COLOR_SPAM,
                "Word Frequency",
            )
            st.pyplot(fig_spam_freq, width="stretch")
            plt.close(fig_spam_freq)
        with w2:
            fig_ham_freq = plot_top_words_bar(
                ds_summary["top_words_ham"][:15],
                "Top 15 Words in Ham Messages",
                COLOR_HAM,
                "Word Frequency",
            )
            st.pyplot(fig_ham_freq, width="stretch")
            plt.close(fig_ham_freq)

        st.divider()
        st.markdown("#### Browse Sample Messages")
        f1, f2, f3 = st.columns([1.0, 2.0, 1.0])
        label_filter = f1.selectbox("Filter by label", ["All", "ham", "spam"])
        search_query = f2.text_input("Search keyword", placeholder="e.g. free, call, dinner")
        max_rows = f3.slider("Rows to display", min_value=10, max_value=100, value=25, step=5)

        filtered = df.copy()
        if label_filter != "All":
            filtered = filtered[filtered["label"] == label_filter]
        if search_query.strip():
            filtered = filtered[
                filtered["message"].str.contains(search_query.strip(), case=False, regex=False)
            ]

        st.caption(f"Showing {min(len(filtered), max_rows):,} of {len(filtered):,} matching messages.")
        st.dataframe(
            filtered[["label", "char_len", "word_count", "message"]].head(max_rows).rename(
                columns={
                    "label": "Label",
                    "char_len": "Chars",
                    "word_count": "Words",
                    "message": "Message",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    # =========================================================================
    # TAB 3: MODEL EVALUATION
    # =========================================================================
    with tab_eval:
        split_info = metrics["split_info"]
        st.markdown("### Model Evaluation & Comparison")
        st.write(
            f"Both models were trained on **{split_info['train_size']:,}** unique messages and evaluated on "
            f"**{split_info['test_size']:,}** unseen test messages "
            f"(**{split_info['test_ham_count']:,} ham**, **{split_info['test_spam_count']:,} spam**)."
        )

        st.markdown(
            f"""
            <div class="winner-banner">
                <strong>🏆 Winning Model: {best_name}</strong><br>
                Selected by <strong>{metrics['selection_metric']}</strong> —
                achieving <strong>{best_metrics['f1'] * 100:.2f}% F1-Score</strong>,
                <strong>{best_metrics['precision'] * 100:.2f}% Precision</strong>,
                <strong>{best_metrics['recall'] * 100:.2f}% Recall</strong>, and
                <strong>{best_metrics['accuracy'] * 100:.2f}% Accuracy</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        eval_df = pd.DataFrame(
            [
                {
                    "Model": "Naive Bayes",
                    "Accuracy": f"{nb_metrics['accuracy'] * 100:.2f}%",
                    "Precision (Spam)": f"{nb_metrics['precision'] * 100:.2f}%",
                    "Recall (Spam)": f"{nb_metrics['recall'] * 100:.2f}%",
                    "F1-Score (Spam)": f"{nb_metrics['f1'] * 100:.2f}%",
                    "ROC-AUC": f"{nb_metrics['roc_auc']:.4f}",
                    "Avg Precision": f"{nb_metrics['avg_precision']:.4f}",
                },
                {
                    "Model": "Logistic Regression",
                    "Accuracy": f"{lr_metrics['accuracy'] * 100:.2f}%",
                    "Precision (Spam)": f"{lr_metrics['precision'] * 100:.2f}%",
                    "Recall (Spam)": f"{lr_metrics['recall'] * 100:.2f}%",
                    "F1-Score (Spam)": f"{lr_metrics['f1'] * 100:.2f}%",
                    "ROC-AUC": f"{lr_metrics['roc_auc']:.4f}",
                    "Avg Precision": f"{lr_metrics['avg_precision']:.4f}",
                },
            ]
        )
        st.dataframe(eval_df, hide_index=True, width="stretch")

        fig_comp = plot_model_comparison_bars(nb_metrics, lr_metrics)
        st.pyplot(fig_comp, width="stretch")
        plt.close(fig_comp)

        st.divider()
        st.markdown("#### Confusion Matrices (What Did Each Model Get Right & Wrong?)")
        cm1, cm2 = st.columns(2, gap="large")
        with cm1:
            fig_cm_nb = plot_confusion_matrix(
                nb_metrics["confusion_matrix"], "Naive Bayes Confusion Matrix", "Purples"
            )
            st.pyplot(fig_cm_nb, width="stretch")
            plt.close(fig_cm_nb)
        with cm2:
            fig_cm_lr = plot_confusion_matrix(
                lr_metrics["confusion_matrix"], "Logistic Regression Confusion Matrix", "Blues"
            )
            st.pyplot(fig_cm_lr, width="stretch")
            plt.close(fig_cm_lr)

        st.divider()
        st.markdown("#### ROC & Precision-Recall Curves")
        r1, r2 = st.columns(2, gap="large")
        with r1:
            fig_roc = plot_roc_curves(nb_metrics, lr_metrics)
            st.pyplot(fig_roc, width="stretch")
            plt.close(fig_roc)
        with r2:
            fig_pr = plot_pr_curves(nb_metrics, lr_metrics)
            st.pyplot(fig_pr, width="stretch")
            plt.close(fig_pr)

        with st.expander("📖 Beginner Glossary: What do these metrics mean?"):
            st.markdown(
                """
                - **Accuracy**: Overall percentage of messages classified correctly.
                - **Precision (Spam)**: Out of all messages flagged as spam, how many were *actually* spam? High precision = very few false alarms.
                - **Recall (Spam)**: Out of all real spam messages, how many did the model catch? High recall = very few missed spam texts.
                - **F1-Score**: A single balanced score combining Precision and Recall. Ideal for imbalanced datasets like SMS spam.
                - **ROC-AUC**: How well the model separates Spam from Ham across all probability thresholds (1.0 is perfect, 0.5 is guessing).
                - **False Alarm**: A normal text accidentally flagged as spam. **Missed Spam**: A spam text that slipped through.
                """
            )

        with st.expander("🔎 Detailed Classification Reports"):
            rc1, rc2 = st.columns(2)
            with rc1:
                st.markdown("**Naive Bayes**")
                st.dataframe(
                    pd.DataFrame(nb_metrics["classification_report"]).T.round(4),
                    width="stretch",
                )
            with rc2:
                st.markdown("**Logistic Regression**")
                st.dataframe(
                    pd.DataFrame(lr_metrics["classification_report"]).T.round(4),
                    width="stretch",
                )

    # =========================================================================
    # TAB 4: IMPORTANT WORDS & BEGINNER GUIDE
    # =========================================================================
    with tab_words:
        st.markdown(f"### Global Important Words — {active_name}")
        st.write(
            "These are the strongest overall words and 2-word phrases that "
            f"**{active_name}** learned from the training dataset to tell Spam apart from Ham. "
            "Switch the active model in the sidebar to compare what each model focuses on."
        )

        active_top = metrics["models"][active_key]["top_words"]
        score_label = (
            "Log-Likelihood Strength"
            if active_key == "naive_bayes"
            else "Coefficient Weight Strength"
        )

        iw1, iw2 = st.columns(2, gap="large")
        with iw1:
            fig_g_spam = plot_top_words_bar(
                active_top["spam"][:15],
                f"Top 15 Spam Signals ({active_name})",
                COLOR_SPAM,
                score_label,
            )
            st.pyplot(fig_g_spam, width="stretch")
            plt.close(fig_g_spam)
        with iw2:
            fig_g_ham = plot_top_words_bar(
                active_top["ham"][:15],
                f"Top 15 Ham Signals ({active_name})",
                COLOR_HAM,
                score_label,
            )
            st.pyplot(fig_g_ham, width="stretch")
            plt.close(fig_g_ham)

        st.divider()
        st.markdown("### How SpamShield AI Works (In 4 Simple Steps)")
        s1, s2, s3, s4 = st.columns(4)
        steps = [
            (
                s1,
                "Step 1",
                "Clean & Split Data",
                "We load the UCI SMS Spam dataset, remove exact duplicate messages, and split it into 80% training and 20% unseen test data.",
            ),
            (
                s2,
                "Step 2",
                "TF-IDF Features",
                "Computers can't read raw text. TF-IDF turns words and 2-word phrases into numbers that highlight rare, meaningful clues.",
            ),
            (
                s3,
                "Step 3",
                "Train 2 Models",
                "Naive Bayes uses word probabilities, while Logistic Regression learns weights for each word to separate Spam from Ham.",
            ),
            (
                s4,
                "Step 4",
                "Predict & Explain",
                "The saved pipeline predicts Spam/Ham, reports confidence, and shows exactly which words pushed the score.",
            ),
        ]
        for col, badge, title, desc in steps:
            with col:
                st.markdown(
                    f"""
                    <div class="step-card">
                        <span class="step-num">{badge}</span>
                        <h4 style="margin:0.15rem 0 0.45rem 0;">{title}</h4>
                        <p class="small-muted" style="margin:0;">{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("")
        st.info(
            "**Tip:** Want to retrain with your own SMS messages later? Add rows to `data/sms_spam.csv` "
            "using the columns `label,message` and run `python train_model.py`."
        )


if __name__ == "__main__":
    main()
