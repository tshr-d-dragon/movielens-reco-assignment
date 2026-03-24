import json
import logging

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    ARTIFACTS_DIR,
    COLLAB_DEFAULT_TOP_N,
    COLLAB_MIN_COMMON_RATINGS,
    COLLAB_TOP_K_USERS,
    DATA_DIR,
)
from utils import download_movielens_data

logger = logging.getLogger(__name__)

_ARTIFACT_PREFIX = "collab_"


class CollaborativeFilteringModel:
    """User-User Collaborative Filtering recommendation model.

    Identifies users who share similar rating patterns and recommends movies
    that like-minded neighbours enjoyed but the target user has not yet seen.
    """

    def __init__(self) -> None:
        download_movielens_data()
        self.movies = pd.read_csv(DATA_DIR / "movies.csv")

        if self._artifacts_exist():
            self._load_artifacts()
        else:
            self._build_and_save()

        logger.info(
            "CollaborativeFilteringModel ready — %d users, %d movies",
            len(self.user_to_idx),
            len(self.movie_to_idx),
        )

    # ------------------------------------------------------------------
    # Artifact management
    # ------------------------------------------------------------------

    def _artifacts_exist(self) -> bool:
        required = [
            "sim_matrix.npy",
            "R_centred.npy",
            "R_original.npy",
            "user_means.npy",
            "user_to_idx.json",
            "idx_to_user.json",
            "movie_to_idx.json",
            "idx_to_movie.json",
        ]
        return all(
            (ARTIFACTS_DIR / f"{_ARTIFACT_PREFIX}{f}").exists()
            for f in required
        )

    def _load_artifacts(self) -> None:
        logger.info("Loading precomputed collaborative filtering artifacts …")
        p = ARTIFACTS_DIR / _ARTIFACT_PREFIX

        self.sim_matrix = np.load(f"{p}sim_matrix.npy")
        self.R_centred = np.load(f"{p}R_centred.npy")
        self.R_original = np.load(f"{p}R_original.npy")
        self.user_means = np.load(f"{p}user_means.npy")

        with open(f"{p}user_to_idx.json", encoding="utf-8") as f:
            self.user_to_idx = {
                int(k): v for k, v in json.load(f).items()
            }
        with open(f"{p}idx_to_user.json", encoding="utf-8") as f:
            self.idx_to_user = {
                int(k): v for k, v in json.load(f).items()
            }
        with open(f"{p}movie_to_idx.json", encoding="utf-8") as f:
            self.movie_to_idx = {
                int(k): v for k, v in json.load(f).items()
            }
        with open(f"{p}idx_to_movie.json", encoding="utf-8") as f:
            self.idx_to_movie = {
                int(k): v for k, v in json.load(f).items()
            }

    def _save_artifacts(self) -> None:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        p = ARTIFACTS_DIR / _ARTIFACT_PREFIX

        np.save(f"{p}sim_matrix.npy", self.sim_matrix)
        np.save(f"{p}R_centred.npy", self.R_centred)
        np.save(f"{p}R_original.npy", self.R_original)
        np.save(f"{p}user_means.npy", self.user_means)

        for name, obj in [
            ("user_to_idx", self.user_to_idx),
            ("idx_to_user", self.idx_to_user),
            ("movie_to_idx", self.movie_to_idx),
            ("idx_to_movie", self.idx_to_movie),
        ]:
            with open(f"{p}{name}.json", "w", encoding="utf-8") as f:
                json.dump(obj, f)

        logger.info(
            "Collaborative filtering artifacts saved to %s",
            ARTIFACTS_DIR,
        )

    # ------------------------------------------------------------------
    # Build pipeline (mirrors the notebook logic)
    # ------------------------------------------------------------------

    def _build_and_save(self) -> None:
        logger.info("Building collaborative filtering model from scratch …")
        ratings = pd.read_csv(DATA_DIR / "ratings.csv")

        user_ids = sorted(ratings["userId"].unique())
        movie_ids = sorted(ratings["movieId"].unique())

        self.user_to_idx = {int(uid): i for i, uid in enumerate(user_ids)}
        self.idx_to_user = {
            i: int(uid)
            for uid, i in self.user_to_idx.items()
        }
        self.movie_to_idx = {int(mid): j for j, mid in enumerate(movie_ids)}
        self.idx_to_movie = {
            j: int(mid)
            for mid, j in self.movie_to_idx.items()
        }

        n_u = len(self.user_to_idx)
        n_m = len(self.movie_to_idx)

        rows = ratings["userId"].map(self.user_to_idx).values
        cols = ratings["movieId"].map(self.movie_to_idx).values
        vals = ratings["rating"].values.astype(np.float32)

        R = sparse.csr_matrix((vals, (rows, cols)), shape=(n_u, n_m))
        self.R_original = R.toarray()

        # Mean-centre
        R_dense = self.R_original.copy()
        self.user_means = np.zeros(n_u, dtype=np.float64)
        for i in range(n_u):
            rated_mask = R_dense[i] != 0
            if rated_mask.any():
                self.user_means[i] = R_dense[i, rated_mask].mean()
                R_dense[i, rated_mask] -= self.user_means[i]
        self.R_centred = R_dense.astype(np.float32)

        # Cosine similarity with minimum co-rated filter
        self.sim_matrix = cosine_similarity(self.R_centred).astype(np.float32)
        np.fill_diagonal(self.sim_matrix, 0.0)

        rated_binary = (self.R_original != 0).astype(np.float32)
        co_rated_counts = rated_binary @ rated_binary.T
        mask = co_rated_counts < COLLAB_MIN_COMMON_RATINGS
        self.sim_matrix[mask] = 0.0

        self._save_artifacts()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _validate_user(self, user_id: int) -> int:
        if user_id not in self.user_to_idx:
            raise ValueError(
                f"Unknown user_id={user_id}. "
                f"Valid range: {min(self.user_to_idx)}–{max(self.user_to_idx)}"
            )
        return self.user_to_idx[user_id]

    def predict(
        self, user_id: int, top_n: int = COLLAB_DEFAULT_TOP_N
    ) -> list[dict]:
        """Return top-N movie recommendations for the given user."""
        u_idx = self._validate_user(user_id)

        sims = self.sim_matrix[u_idx]
        top_k_indices = np.argsort(sims)[::-1][:COLLAB_TOP_K_USERS]
        top_k_sims = sims[top_k_indices]

        rated_mask = self.R_original[u_idx] != 0
        n_m = self.R_original.shape[1]

        predictions: dict[int, float] = {}
        for j in range(n_m):
            if rated_mask[j]:
                continue

            nb_who_rated = self.R_original[top_k_indices, j] != 0
            if not nb_who_rated.any():
                continue

            relevant_sims = top_k_sims[nb_who_rated]
            relevant_centred = self.R_centred[top_k_indices[nb_who_rated], j]

            denom = np.abs(relevant_sims).sum()
            if denom == 0:
                continue

            predictions[j] = float(
                self.user_means[u_idx]
                + (relevant_sims @ relevant_centred) / denom
            )

        top_recs = sorted(
            predictions.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:top_n]

        results = []
        for rank, (movie_idx, pred_rating) in enumerate(top_recs, 1):
            movie_id = self.idx_to_movie[movie_idx]
            movie_row = self.movies[self.movies["movieId"] == movie_id].iloc[0]
            results.append(
                {
                    "rank": rank,
                    "movie_id": int(movie_id),
                    "title": movie_row["title"],
                    "genres": movie_row["genres"],
                    "predicted_rating": round(pred_rating, 4),
                }
            )

        return results

    def get_valid_user_ids(self) -> list[int]:
        return sorted(self.user_to_idx.keys())
