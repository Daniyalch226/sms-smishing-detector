"""
features.py - Text cleaning and feature building for the SMS Smishing Detector.

Both train_model.py and app.py import this file, so the model always sees
exactly the same features in training and in the live demo.

Feature idea (from Mam's project document):
  1. TF-IDF word n-grams      -> which words appear (e.g. "verify account")
  2. TF-IDF character n-grams -> spelling patterns inside words (e.g. "v3rify")
  3. Hand-made features       -> has URL / email / phone, message length,
                                 digit count, suspicious words, etc.
"""

import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

# Words that appear again and again in fraud / advertising SMS.
SUSPICIOUS_WORDS = [
    "verify", "account", "prize", "click", "link", "urgent", "free",
    "winner", "won", "bank", "password", "otp", "claim", "offer",
    "limited", "suspended", "login", "confirm", "reward", "cash",
    "lottery", "congratulations", "selected", "expire", "immediately",
]

URL_RE = re.compile(r"(https?://|www\.|\b[a-z0-9-]+\.(com|net|org|info|xyz|top|click|link|io|co)\b)", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"(\+?\d[\d\s-]{7,}\d)")


def clean_text(text):
    """Simple cleaning: small letters, remove extra spaces.

    We keep numbers and symbols like ! and $ because they are useful
    signals in spam / smishing messages.
    """
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def hand_features(text):
    """Return a small list of hand-made numbers for one SMS.

    Every value is >= 0 so that Multinomial Naive Bayes can also use them.
    """
    raw = str(text)
    low = raw.lower()
    words = low.split()
    digits = sum(ch.isdigit() for ch in raw)
    upper = sum(ch.isupper() for ch in raw)
    letters = sum(ch.isalpha() for ch in raw) or 1
    suspicious = sum(1 for w in SUSPICIOUS_WORDS if w in low)

    return [
        1.0 if URL_RE.search(raw) else 0.0,          # has a link?
        1.0 if EMAIL_RE.search(raw) else 0.0,        # has an email?
        1.0 if PHONE_RE.search(raw) else 0.0,        # has a phone number?
        min(len(raw), 500) / 100.0,                   # message length
        min(len(words), 100) / 20.0,                  # word count
        min(digits, 30) / 10.0,                       # digit count
        digits / max(len(raw), 1),                    # digit ratio
        upper / letters,                              # CAPITAL letter ratio
        min(raw.count("!"), 5) / 2.0,                 # exclamation marks
        1.0 if any(s in raw for s in "$£€") else 0.0,  # money symbol?
        min(suspicious, 6) / 2.0,                     # suspicious word count
    ]


HAND_FEATURE_NAMES = [
    "has_url", "has_email", "has_phone", "length", "word_count",
    "digit_count", "digit_ratio", "capital_ratio", "exclamations",
    "money_symbol", "suspicious_words",
]


class SmsFeatures(BaseEstimator, TransformerMixin):
    """Turn raw SMS text into one big feature table (sparse matrix)."""

    def __init__(self, word_max=6000, char_max=6000):
        self.word_max = word_max
        self.char_max = char_max

    def fit(self, X, y=None):
        texts = [clean_text(t) for t in X]
        # Word TF-IDF: single words + pairs of words ("verify account").
        self.word_vec_ = TfidfVectorizer(
            ngram_range=(1, 2), max_features=self.word_max,
            sublinear_tf=True, min_df=2,
        )
        self.word_vec_.fit(texts)
        # Character TF-IDF: small letter pieces inside words.
        # This catches tricks like "v3rify" or "acc0unt".
        self.char_vec_ = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5),
            max_features=self.char_max, sublinear_tf=True, min_df=2,
        )
        self.char_vec_.fit(texts)
        return self

    def transform(self, X):
        texts = [clean_text(t) for t in X]
        word_part = self.word_vec_.transform(texts)
        char_part = self.char_vec_.transform(texts)
        hand_part = sparse.csr_matrix(
            np.array([hand_features(t) for t in X], dtype=float)
        )
        return sparse.hstack([word_part, char_part, hand_part]).tocsr()

    def word_vocabulary(self):
        """Word TF-IDF feature names, in column order (for explainability)."""
        return list(self.word_vec_.get_feature_names_out())
