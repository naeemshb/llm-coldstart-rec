"""Content features for items, from simplest to a pretrained language model.

Every embedder takes the items table and returns a dense (n_items, d) array with L2-normalised
rows, so one ridge-lambda grid suits all of them and cosine similarity is a dot product.

  genre     multi-hot genre indicators                 (does any content help?)
  tfidf     TF-IDF of the item text, words + bigrams    (do the title words add to genres?)
  minilm    sentence-transformers/all-MiniLM-L6-v2      (does a pretrained text encoder add more?)

The LLM mean-pooled embedder is added with phase 2, when that model is chosen.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import genre_list

SENTENCE_MODELS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2"}


def _l2(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def genre_features(items: pd.DataFrame) -> np.ndarray:
    genres = genre_list(items)
    pos = {g: i for i, g in enumerate(genres)}
    X = np.zeros((len(items), len(genres)))
    for r, gs in enumerate(items.genres):
        X[r, [pos[g] for g in gs]] = 1.0
    return _l2(X)


def tfidf_features(items: pd.DataFrame, max_features=5000) -> np.ndarray:
    # Fitting the vocabulary on all item texts (cold included) uses no ratings, only the
    # catalogue text a real system has for a new item, so it is not leakage.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True)
    X = vec.fit_transform(items.text).toarray()
    return _l2(X)


def best_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def sentence_features(items: pd.DataFrame, model_name: str, batch_size=128) -> np.ndarray:
    """Encode item text with a sentence-transformers model. The model is loaded from the local
    Hugging Face cache; `local_files_only=True` makes a missing model an error, never a download."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=best_device(), local_files_only=True)
    X = model.encode(list(items.text), batch_size=batch_size, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False)
    return X.astype(np.float64)


def compute_features(name: str, items: pd.DataFrame):
    """Return (features, seconds)."""
    t0 = time.perf_counter()
    if name == "genre":
        X = genre_features(items)
    elif name == "tfidf":
        X = tfidf_features(items)
    elif name in SENTENCE_MODELS:
        X = sentence_features(items, SENTENCE_MODELS[name])
    else:
        raise ValueError(f"unknown feature {name}")
    return X, time.perf_counter() - t0
