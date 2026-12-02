# CODSOFT_TASK4 — SMS Spam Detection

A machine learning project for **CodSoft Task 4** that classifies SMS messages as **Spam** or **Ham** (legitimate) using TF-IDF text feature extraction and scikit-learn classifiers.

## Project Structure

- `spam_detection.ipynb` — End-to-end Jupyter notebook for loading, preprocessing, vectorizing, training, evaluating, and testing SMS messages.
- `spam.csv` — SMS dataset (`latin-1` encoded) containing 5,572 labeled messages.
- `README.md` — Project documentation.

## Dataset Overview

After selecting the `v1` (label) and `v2` (message) columns from `spam.csv`:

- **Total messages:** 5,572 (0 missing values)
- **Ham (`0`):** 4,825
- **Spam (`1`):** 747
- **Train/Test split:** 80% training (4,457 messages) / 20% testing (1,115 messages) with `random_state=42`

## Approach

1. **Preprocessing:** Load `spam.csv` with `encoding="latin-1"`, keep columns `v1` and `v2`, rename them to `label` and `message`, and map `ham` to `0` and `spam` to `1`.
2. **Feature Extraction:** Transform message text with `TfidfVectorizer(stop_words="english", lowercase=True)`, producing a `(4457, 7472)` training feature matrix.
3. **Modeling & Evaluation:** Train and compare `MultinomialNB()` and `LogisticRegression(max_iter=1000)` on the 1,115-message test set (965 ham, 150 spam).
4. **Inference Helper:** Includes a `check(msg)` function using the trained Naive Bayes model to classify custom SMS strings as `"SPAM"` or `"HAM"`.

## Model Results

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | Confusion Matrix |
| --- | :---: | :---: | :---: | :---: | --- |
| **Multinomial Naive Bayes** | 0.9668 | 1.0000 | 0.7533 | 0.8593 | `[[965, 0], [37, 113]]` |
| **Logistic Regression** | 0.9525 | 0.9709 | 0.6667 | 0.7905 | `[[962, 3], [50, 100]]` |

## Getting Started

### Prerequisites

- Python 3
- `pandas`
- `scikit-learn`
- Jupyter Notebook (or VS Code with the Jupyter extension)

### Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/itzadi1307/CODSOFT_TASK4.git
   cd CODSOFT_TASK4
   ```
2. Install dependencies:
   ```bash
   pip install pandas scikit-learn jupyter
   ```
3. Open and run `spam_detection.ipynb`:
   ```bash
   jupyter notebook spam_detection.ipynb
   ```
