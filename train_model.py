"""
train_model.py - Train and compare 4 classifiers for the SMS Smishing Detector.

Run it once (from inside this folder):
    py -3.10 train_model.py

It will:
  1. Load data/Dataset_5971.csv  (5,971 SMS: ham / spam / smishing)
  2. Split 80% train / 20% test (stratified = same class ratio in both)
  3. Tune 4 models with GridSearchCV (5-fold cross-validation)
       - Multinomial Naive Bayes
       - Logistic Regression
       - Linear SVM
       - Random Forest
  4. Report accuracy, precision, recall, macro F1 + per-class results
  5. Save the best model to model/best_model.joblib
  6. Save all results to model/results.json  (the app reads this file)

Class imbalance: ham is 81% of the data, spam 8%, smishing 11%.
So Logistic Regression, SVM and Random Forest use class_weight="balanced"
(the small classes get more importance). Naive Bayes has no class_weight
option, so it uses the natural class priors - we note this in the report.
"""

import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from features import EMAIL_RE, PHONE_RE, SUSPICIOUS_WORDS, URL_RE, SmsFeatures

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "Dataset_5971.csv"
MODEL_DIR = BASE / "model"
RANDOM_STATE = 42
LABELS = ["ham", "spam", "smishing"]


def load_data():
    df = pd.read_csv(DATA_FILE)
    df.columns = [c.strip().upper() for c in df.columns]
    df["LABEL"] = df["LABEL"].astype(str).str.strip().str.lower()
    df["TEXT"] = df["TEXT"].astype(str)
    df = df[df["LABEL"].isin(LABELS)].reset_index(drop=True)
    return df


def make_models():
    """The 4 classifiers from Mam's document, each with a small tuning grid."""
    return {
        "Multinomial Naive Bayes": (
            MultinomialNB(),
            {"clf__alpha": [0.01, 0.1, 0.5, 1.0]},
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced",
                               random_state=RANDOM_STATE),
            {"clf__C": [0.5, 1, 5, 10]},
        ),
        "Linear SVM": (
            LinearSVC(class_weight="balanced", random_state=RANDOM_STATE,
                      max_iter=3000, dual="auto"),
            {"clf__C": [0.1, 0.5, 1, 2]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced_subsample",
                                   random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__n_estimators": [200, 400],
             "clf__max_depth": [None, 40]},
        ),
    }


def evaluate(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    per_p, per_r, per_f, per_s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(p), 4),
        "recall_macro": round(float(r), 4),
        "f1_macro": round(float(f), 4),
        "per_class": {
            lab: {"precision": round(float(per_p[i]), 4),
                  "recall": round(float(per_r[i]), 4),
                  "f1": round(float(per_f[i]), 4),
                  "support": int(per_s[i])}
            for i, lab in enumerate(LABELS)
        },
    }


def top_words_per_class(pipeline, X_train, y_train, n=12):
    """Explainability: the words that push the model towards each class.

    For linear models (Logistic Regression / SVM) and Naive Bayes we read
    the model's own word weights. For Random Forest there are no word
    weights per class, so we use the average TF-IDF of each class instead.
    """
    feats = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    # Calibrated SVM wraps the real model inside.
    if isinstance(clf, CalibratedClassifierCV):
        clf = clf.calibrated_classifiers_[0].estimator
    vocab = feats.word_vocabulary()
    n_word = len(vocab)

    weights = None
    if hasattr(clf, "coef_"):                    # Logistic Regression / SVM
        weights = np.asarray(clf.coef_)[:, :n_word]
        classes = list(clf.classes_)
    elif hasattr(clf, "feature_log_prob_"):       # Naive Bayes
        # Log-probabilities are all negative, so compare each class
        # against the average of the other classes. A big positive
        # difference = word strongly linked with this class.
        logp = np.asarray(clf.feature_log_prob_)[:, :n_word]
        weights = logp - (logp.sum(axis=0, keepdims=True) - logp) / (len(logp) - 1)
        classes = list(clf.classes_)

    result = {}
    if weights is not None:
        for lab in LABELS:
            row = weights[classes.index(lab)]
            # Strongest words first; skip number-only / 1-2 letter noise
            # tokens so the explainability panel stays readable.
            picked = []
            blocked = {"dogging", "sex", "xxx", "porn", "naked", "horny"}
            for i in np.argsort(row)[::-1]:
                word = vocab[i]
                if len(word) >= 3 and any(ch.isalpha() for ch in word) \
                        and not any(ch.isdigit() for ch in word) \
                        and not any(b in word for b in blocked):
                    picked.append(word)
                if len(picked) == n:
                    break
            result[lab] = picked
    else:  # Random Forest fallback: average word TF-IDF inside each class
        matrix = feats.word_vec_.transform([str(t).lower() for t in X_train])
        y_arr = np.array(y_train)
        for lab in LABELS:
            mean = np.asarray(matrix[y_arr == lab].mean(axis=0)).ravel()
            best = np.argsort(mean)[::-1][:n]
            result[lab] = [vocab[i] for i in best]
    return result


def error_reason(text, true_label, pred_label):
    """Plain-English guess for why the model got this SMS wrong."""
    low = str(text).lower()
    has_url = bool(URL_RE.search(str(text)))
    has_phone = bool(PHONE_RE.search(str(text)))
    has_email = bool(EMAIL_RE.search(str(text)))
    sus = [w for w in SUSPICIOUS_WORDS if w in low]
    words = len(low.split())

    reasons = []
    if true_label == "smishing" and not (has_url or has_phone or has_email):
        reasons.append("fraud message but it has no link, email or phone number, so the strongest danger signals are missing")
    if true_label == "ham" and has_url:
        reasons.append("normal message that contains a link, which usually looks like smishing")
    if true_label == "ham" and sus:
        reasons.append("normal message using words like '" + "', '".join(sus[:3]) + "' that often appear in fraud SMS")
    if true_label == "spam" and pred_label == "smishing":
        reasons.append("advertising message written like a fraud message (prize / offer / click style words)")
    if true_label == "smishing" and pred_label == "spam":
        reasons.append("fraud message that looks like a simple advertisement, so the model chose spam")
    if words <= 6:
        reasons.append("very short message, so there are too few words for the model to judge")
    if not reasons:
        reasons.append("wording is close to the " + pred_label + " class examples the model learned from")
    return "; ".join(reasons[:2]).capitalize() + "."


def pick_samples(df):
    """One clear, classroom-safe real example per class for the demo buttons."""
    # Keep adult / offensive dataset rows out of the demo buttons.
    block = (r"sex|adult|xxx|porn|naked|horny|randy|babe|chat now|"
             r"fuck|shit|bitch|dick|pussy|viagra|casino|betting")
    prefer = {
        "ham": r"tomorrow|meeting|home|call me|see you|thanks|dinner|lunch",
        "spam": r"free|offer|discount|sale|win|prize|voucher|deal",
        "smishing": r"bank|account|verify|suspended|security|password|login",
    }
    samples = {}
    for lab in LABELS:
        part = df[df["LABEL"] == lab].copy()
        part = part[~part["TEXT"].str.contains(block, case=False, regex=True)]
        part["len"] = part["TEXT"].str.len()
        part = part[(part["len"] >= 60) & (part["len"] <= 180)]
        nice = part[part["TEXT"].str.contains(prefer[lab], case=False, regex=True)]
        if lab == "smishing":
            with_url = nice[nice["TEXT"].str.contains(r"http|www\.", case=False)]
            if len(with_url):
                nice = with_url
        if len(nice):
            part = nice
        samples[lab] = str(part.iloc[len(part) // 2]["TEXT"]).strip()
    return samples


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    df = load_data()
    counts = Counter(df["LABEL"])
    print(f"Dataset: {len(df)} rows | " +
          ", ".join(f"{lab}={counts[lab]}" for lab in LABELS))

    X_train, X_test, y_train, y_test = train_test_split(
        df["TEXT"], df["LABEL"], test_size=0.20,
        stratify=df["LABEL"], random_state=RANDOM_STATE)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    fitted = {}

    for name, (clf, grid) in make_models().items():
        start = time.time()
        pipe = Pipeline([("features", SmsFeatures()), ("clf", clf)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        metrics = evaluate(y_test, pred)
        metrics["best_params"] = {k.replace("clf__", ""): v
                                  for k, v in search.best_params_.items()}
        metrics["cv_f1_macro"] = round(float(search.best_score_), 4)
        metrics["train_seconds"] = round(time.time() - start, 1)
        results[name] = metrics
        fitted[name] = search.best_estimator_
        print(f"\n{name}: accuracy={metrics['accuracy']:.4f} "
              f"macro-F1={metrics['f1_macro']:.4f} "
              f"best={metrics['best_params']} ({metrics['train_seconds']}s)")

    # Best model = highest macro F1 on the test set (fair for imbalanced data).
    best_name = max(results, key=lambda n: results[n]["f1_macro"])
    best_pipe = fitted[best_name]
    print(f"\nBest model: {best_name}")

    # Linear SVM has no predict_proba, so wrap it with calibration.
    # This gives honest confidence percentages in the demo.
    if best_name == "Linear SVM":
        print("Calibrating SVM so the demo can show confidence %...")
        calibrated = CalibratedClassifierCV(best_pipe, cv=5)
        calibrated.fit(X_train, y_train)
        best_pipe = calibrated

    y_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=LABELS).tolist()
    print("\nConfusion matrix (rows = real, columns = predicted), order:", LABELS)
    for lab, row in zip(LABELS, cm):
        print(f"  {lab:9s} {row}")
    print("\n" + classification_report(y_test, y_pred, labels=LABELS,
                                       digits=4, zero_division=0))

    # Error analysis: 10 wrongly classified test examples with reasons.
    test_df = pd.DataFrame({"text": X_test.values, "true": y_test.values,
                            "pred": y_pred})
    wrong = test_df[test_df["true"] != test_df["pred"]].copy()
    # Show a mix: smishing mistakes first (most important), then others.
    wrong["priority"] = wrong["true"].map({"smishing": 0, "spam": 1, "ham": 2})
    wrong = wrong.sort_values(["priority"]).head(10)
    errors = [{
        "text": str(r.text)[:300],
        "true": r.true, "predicted": r.pred,
        "reason": error_reason(r.text, r.true, r.pred),
    } for r in wrong.itertuples()]

    # Top words: need the plain pipeline (not the calibrated wrapper).
    plain_pipe = fitted[best_name]
    top_words = top_words_per_class(plain_pipe, X_train, y_train)

    joblib.dump(best_pipe, MODEL_DIR / "best_model.joblib")
    output = {
        "dataset": {
            "name": "SMS Phishing Dataset for Machine Learning and Pattern Recognition",
            "authors": "Sandhya Mishra & Devpriya Soni (2022)",
            "source": "Mendeley Data, DOI 10.17632/f45bkkt8pr.1",
            "total": int(len(df)),
            "counts": {lab: int(counts[lab]) for lab in LABELS},
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        },
        "models": results,
        "best_model": best_name,
        "confusion_matrix": {"labels": LABELS, "matrix": cm},
        "top_words": top_words,
        "errors": errors,
        "samples": pick_samples(df),
        "imbalance_note": (
            "Ham is 81% of the data, so Logistic Regression, Linear SVM and "
            "Random Forest were trained with class_weight='balanced' to give "
            "spam and smishing more importance. Multinomial Naive Bayes has "
            "no class_weight option and used natural class priors."
        ),
    }
    with open(MODEL_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved model  -> {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved results-> {MODEL_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
