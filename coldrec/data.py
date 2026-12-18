"""Data loading: MovieLens-1M and a synthetic generator with the same shape.

Both loaders return a `Dataset`:
  R      dense users x items rating matrix, 0 = missing (same convention as the RLS repository)
  items  one row per column of R: item_id, title, year, genres (list), text
  ratings long-format ratings with user_idx / item_idx pointing into R (timestamps kept for phase 2)

Only items with at least one rating are kept, so every column of R can be evaluated.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    name: str
    R: np.ndarray
    items: pd.DataFrame
    ratings: pd.DataFrame

    @property
    def shape(self):
        return self.R.shape


def item_text(title: str, year, genres: list[str]) -> str:
    """The text every content feature is built from: "Title (Year). Genres: A, B"."""
    year_part = f" ({year})" if year is not None and not pd.isna(year) else ""
    return f"{title}{year_part}. Genres: {', '.join(genres)}"


def _to_dataset(name: str, ratings: pd.DataFrame, items: pd.DataFrame) -> Dataset:
    """Re-index users and items to contiguous 0..n-1 and build the dense matrix."""
    rated = np.sort(ratings.item_id.unique())
    items = items.set_index("item_id").loc[rated].reset_index()
    item_pos = pd.Series(np.arange(len(rated)), index=rated)
    users = np.sort(ratings.user_id.unique())
    user_pos = pd.Series(np.arange(len(users)), index=users)

    ratings = ratings.assign(user_idx=user_pos.loc[ratings.user_id].values,
                             item_idx=item_pos.loc[ratings.item_id].values)
    R = np.zeros((len(users), len(rated)))
    R[ratings.user_idx.values, ratings.item_idx.values] = ratings.rating.values.astype(float)
    items["text"] = [item_text(t, y, g) for t, y, g in zip(items.title, items.year, items.genres)]
    return Dataset(name, R, items, ratings.reset_index(drop=True))


def load_movielens_1m(data_dir: str) -> Dataset:
    """Read ratings.dat and movies.dat (separator '::') from the extracted ml-1m folder."""
    rpath, mpath = os.path.join(data_dir, "ratings.dat"), os.path.join(data_dir, "movies.dat")
    for p in (rpath, mpath):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found. Download MovieLens-1M from https://grouplens.org/datasets/movielens/1m/")
    ratings = pd.read_csv(rpath, sep="::", engine="python", header=None,
                          names=["user_id", "item_id", "rating", "timestamp"])
    movies = pd.read_csv(mpath, sep="::", engine="python", header=None, encoding="latin-1",
                         names=["item_id", "raw_title", "genres"])
    # "Toy Story (1995)" -> title "Toy Story", year 1995
    m = movies.raw_title.str.extract(r"^(.*)\s+\((\d{4})\)\s*$")
    movies["title"] = m[0].fillna(movies.raw_title).str.strip()
    movies["year"] = pd.to_numeric(m[1], errors="coerce").astype("Int64")
    movies["genres"] = movies.genres.str.split("|")
    return _to_dataset("movielens-1m", ratings, movies[["item_id", "title", "year", "genres"]])


# A small vocabulary for synthetic titles. Each word gets a direction in latent space, and an
# item's title is made of the words closest to its latent vector, so titles carry real but
# partial signal about the item (as real titles loosely do).
_WORDS = ("night star river house blood love city war ghost dream summer king girl road fire "
          "island secret game last black white storm heart wild dark lost sky lady time iron "
          "moon angel shadow golden silent ocean empire hunter garden winter").split()


def make_synthetic(n_users=600, n_items=400, rank=8, n_genres=12, density=0.08, noise=0.5,
                   bias_std=0.5, seed=0) -> Dataset:
    """Low-rank ratings with user and item biases and skewed popularity, plus genres and titles that
    depend on the item factors.

    rating = clip(round(3.5 + b_u + b_i + u.v / sqrt(rank) + noise * eps), 1, 5), observed with
    probability proportional to (user activity x item popularity), both log-normal. The biases
    mimic real data, where some users rate everything high and some items are liked by most.
    Here the item bias is also written into the item vector (first coordinate), so text that
    reflects the item vector can predict it.
    """
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n_users, rank))
    V = rng.standard_normal((n_items, rank))
    b_user = bias_std * rng.standard_normal(n_users)
    b_item = bias_std * V[:, 0]
    full = (3.5 + b_user[:, None] + b_item[None, :] + U @ V.T / np.sqrt(rank)
            + noise * rng.standard_normal((n_users, n_items)))
    full = np.clip(np.round(full), 1, 5)

    act = rng.lognormal(0, 0.6, n_users)
    pop = rng.lognormal(0, 0.8, n_items)
    p = np.clip(density * np.outer(act / act.mean(), pop / pop.mean()), 0, 1)
    observed = rng.random((n_users, n_items)) < p
    users, cols = np.nonzero(observed)
    ratings = pd.DataFrame({"user_id": users, "item_id": cols, "rating": full[users, cols],
                            "timestamp": rng.integers(0, 10**6, len(users))})

    genre_dirs = rng.standard_normal((n_genres, rank))
    word_dirs = rng.standard_normal((len(_WORDS), rank))
    gscore, wscore = V @ genre_dirs.T, V @ word_dirs.T
    items = pd.DataFrame({
        "item_id": np.arange(n_items),
        "title": [" ".join(_WORDS[w] for w in np.argsort(-wscore[j])[:3]).title() for j in range(n_items)],
        "year": rng.integers(1950, 2001, n_items),
        "genres": [[f"Genre{g:02d}" for g in np.argsort(-gscore[j])[:2]] for j in range(n_items)],
    })
    return _to_dataset("synthetic", ratings, items)


def genre_list(items: pd.DataFrame) -> list[str]:
    return sorted({g for gs in items.genres for g in gs})
