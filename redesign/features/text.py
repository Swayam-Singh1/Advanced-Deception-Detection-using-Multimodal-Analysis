"""Text features from official transcripts (train) / ASR text (live demo later)."""

from __future__ import annotations

import re
from typing import Iterable

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


_FILLER_RE = re.compile(r"\b(um+|uh+|er+|ah+|like|you know|amm+)\b", re.I)
_WS_RE = re.compile(r"\s+")


def clean_transcript(text: str) -> str:
    if not text:
        return ""
    t = text.replace("\\", " ").replace('"', " ")
    t = re.sub(r"\([^)]*\)", " ", t)  # stage directions like (pause)
    t = _WS_RE.sub(" ", t).strip().lower()
    return t


def filler_rate(text: str) -> float:
    cleaned = clean_transcript(text)
    if not cleaned:
        return 0.0
    tokens = cleaned.split()
    if not tokens:
        return 0.0
    fillers = len(_FILLER_RE.findall(cleaned))
    return float(fillers) / float(len(tokens))


class TextFeatureExtractor:
    """TF-IDF bag-of-ngrams fit on train transcripts only — same artifact at serve."""

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            preprocessor=clean_transcript,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.fitted = False

    def fit(self, texts: Iterable[str]) -> "TextFeatureExtractor":
        self.vectorizer.fit(list(texts))
        self.fitted = True
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TextFeatureExtractor must be fit or loaded before transform")
        return self.vectorizer.transform(list(texts))

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        X = self.vectorizer.fit_transform(list(texts))
        self.fitted = True
        return X

    def save(self, path: str) -> None:
        joblib.dump({"vectorizer": self.vectorizer, "fitted": self.fitted}, path)

    @classmethod
    def load(cls, path: str) -> "TextFeatureExtractor":
        obj = joblib.load(path)
        inst = cls()
        inst.vectorizer = obj["vectorizer"]
        inst.fitted = obj.get("fitted", True)
        return inst
