# 🛡️ SpamShield AI — SMS Spam Detection Dashboard

An explainable, beginner-friendly SMS spam detection web application built with **Python**, **Streamlit**, and **scikit-learn**.

It classifies SMS messages as **Spam** or **Ham (legitimate)**, reports **confidence probabilities**, highlights the **exact words** behind every prediction, visualizes the **UCI SMS Spam Collection**, and compares **Multinomial Naive Bayes** against **Logistic Regression** using **TF-IDF**.

> 📄 **Project Report:** See [`project_report.pdf`](project_report.pdf) for the complete college submission report (overview, methodology, results, screenshots, limitations, and conclusion).

---

## ✨ Features

- **🔍 Live SMS Prediction & Explainability** — Type any message or try built-in sample buttons to see the verdict, confidence breakdown, side-by-side comparison of both models, color-highlighted words (red = pushes toward Spam, green = pushes toward Ham), and a word-contribution bar chart.
- **📊 Dataset Explorer** — Explore class imbalance, message character length distributions, average/median word stats, top 15 words in Spam vs Ham, and a filterable, searchable SMS browser.
- **📈 Model Evaluation** — Compare Accuracy, Precision, Recall, F1-Score, ROC-AUC, Average Precision, plain-English confusion matrices, ROC curves, Precision-Recall curves, detailed classification reports, and a beginner glossary.
- **💡 Important Words & Guide** — View the strongest global Spam and Ham signals learned by each model and a simple 4-step walkthrough of how SpamShield AI works.

---

## 📸 Screenshots

| Dashboard Overview | Spam Prediction |
| :---: | :---: |
| ![Dashboard Overview](screenshots/01_dashboard_overview.png) | ![Spam Prediction](screenshots/02_spam_prediction.png) |

| Normal (Ham) Prediction | Dataset Explorer |
| :---: | :---: |
| ![Normal Prediction](screenshots/03_ham_prediction.png) | ![Dataset Explorer](screenshots/04_dataset_explorer.png) |

| Model Evaluation | Confusion Matrices & Curves |
| :---: | :---: |
| ![Model Evaluation](screenshots/05_model_evaluation.png) | ![Confusion Matrices and ROC/PR Curves](screenshots/06_confusion_matrices_roc.png) |

---

## 🏆 Model Comparison (Unseen Test Set)

Dataset: **UCI SMS Spam Collection** — `5,574` raw messages (`4,827` ham / `86.60%`, `747` spam / `13.40%`). Exact duplicates (`414` rows) are removed *before* splitting to prevent data leakage, leaving **`5,160` unique messages** split **80/20 stratified** (`4,128` train / `1,032` unseen test: `904` ham, `128` spam).

Both models share the same **TF-IDF vectorizer** (`lowercase=True`, `stop_words="english"`, `ngram_range=(1, 2)`, `min_df=2`, `max_features=10000`, `sublinear_tf=True` → `5,613` features).

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) | ROC-AUC | Avg Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes (`alpha=0.2`)** 🏆 | **98.45%** | **98.28%** | **89.06%** | **93.44%** | 0.9907 | 0.9702 |
| Logistic Regression (`C=5.0`) | 98.06% | 98.21% | 85.94% | 91.67% | **0.9926** | **0.9793** |

- **Confusion Matrix (Naive Bayes):** `902` True Ham, `2` False Alarms, `14` Missed Spam, `114` Caught Spam.
- **Confusion Matrix (Logistic Regression):** `902` True Ham, `2` False Alarms, `18` Missed Spam, `110` Caught Spam.
- **Why Naive Bayes won:** Highest **F1-Score (93.44%)**, balancing catching real spam (*Recall*) while keeping false alarms extremely low (*Precision*).

---

## 📁 Project Structure

```text
Winter_intern_project/
├── app.py                                # Streamlit SpamShield AI dashboard UI
├── prepare_data.py                       # Downloads & converts UCI dataset into CSV
├── train_model.py                        # Trains, compares, and saves ML models
├── explain.py                            # Per-word contribution & HTML highlight helpers
├── requirements.txt                      # Python package dependencies
├── README.md                             # Project documentation (this file)
├── LICENSE                               # MIT License
├── .gitignore                            # Files ignored by Git
├── project_report.pdf                    # Full formatted college submission report
├── data/
│   └── sms_spam.csv                      # Clean UCI SMS Spam Collection CSV (5,574 rows)
├── models/
│   ├── best_model.joblib                 # Winning pipeline (TF-IDF + Naive Bayes)
│   ├── naive_bayes_model.joblib          # Saved Naive Bayes pipeline
│   ├── logistic_regression_model.joblib  # Saved Logistic Regression pipeline
│   └── metrics.json                      # Saved evaluation metrics & chart data
└── screenshots/
    ├── 01_dashboard_overview.png
    ├── 02_spam_prediction.png
    ├── 03_ham_prediction.png
    ├── 04_dataset_explorer.png
    ├── 05_model_evaluation.png
    └── 06_confusion_matrices_roc.png
```

---

## 🚀 Setup & Run Instructions

### Prerequisites
- Python **3.10+** (tested on Python **3.13.2**)
- `pip` package manager

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. (Recommended) Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Rebuild the dataset or re-train models
Both `data/sms_spam.csv` and the trained files inside `models/` are already included, so you can skip straight to Step 5. To reproduce them from scratch:
```bash
python prepare_data.py
python train_model.py
```

### 5. Launch the dashboard
```bash
streamlit run app.py
```
If prompted for an email on your first run, press **Enter** to skip. Your browser will open at `http://localhost:8501`. Press **`Ctrl + C`** in the terminal to stop the server.

---

## 🌐 Deploying Publicly (Optional)

You can host SpamShield AI for free on **[Streamlit Community Cloud](https://share.streamlit.io/)**:
1. Push this repository to a **public GitHub repo**.
2. Sign in to Streamlit Community Cloud with GitHub.
3. Click **New app**, choose this repository, set the main file path to `app.py`, and click **Deploy**.

---
## 🌐 Live Demo

🚀 [Open SpamShield AI Dashboard](https://spamshield-gvrgzf8zgrscqd8ntgajhr.streamlit.app/)

## 🧠 Beginner Guide: Key Concepts

- **Ham vs Spam:** *Ham* means a normal, legitimate SMS; *Spam* means an unwanted promotional, scam, or phishing message.
- **TF-IDF:** Converts words and 2-word phrases into numbers that emphasize distinctive clues (like `"free entry"` or `"claim prize"`) over common filler words.
- **Naive Bayes:** Compares how often each word appears in Spam vs Ham messages using probability rules — fast and strong for text classification.
- **Logistic Regression:** Learns a numeric weight for every word/phrase to estimate the probability that a message is spam.
- **F1-Score:** A single score balancing Precision (low false alarms) and Recall (catching real spam).

---

## ⚠️ Limitations

- The UCI SMS Spam Collection is primarily historical English SMS data (~2011–2012) and may not catch modern phishing lures (e.g., UPI/crypto scams) or non-English/code-mixed messages.
- TF-IDF captures keywords and 2-word phrases rather than deep sentence context or obfuscated spellings (e.g., `"FR33"`).

---

## 📜 License & Acknowledgements

- **License:** [MIT License](LICENSE)
- **Dataset:** Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection).
