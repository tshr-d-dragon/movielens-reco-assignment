import logging

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_RETRIEVAL_TOP_K,
    DEFAULT_RETRIEVAL_TOP_N,
    ENCODING_BATCH_SIZE,
    POPULARITY_QUANTILE,
    RANKING_WEIGHTS,
    SENTENCE_TRANSFORMER_MODEL,
)
from utils import download_movielens_data

logger = logging.getLogger(__name__)

_ARTIFACT_PREFIX = "twostage_"


class TwoStageRetrievalModel:
    """Two-stage retrieval + ranking recommendation model.

    Stage 1 (Retrieval):  Sentence-Transformer → FAISS Index → Top-K
    Stage 2 (Ranking):    Multi-signal weighted scorer → Top-N
        - semantic_similarity (0.40)
        - popularity_score    (0.30)
        - tag_relevance       (0.30)
    """

    def __init__(self) -> None:
        download_movielens_data()

        logger.info(
            "Loading SentenceTransformer: %s",
            SENTENCE_TRANSFORMER_MODEL,
        )
        self.model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)

        if self._artifacts_exist():
            self._load_artifacts()
        else:
            self._build_and_save()

        self._build_faiss_index()

        logger.info(
            "TwoStageRetrievalModel ready — "
            "%d movies indexed, %d-dim embeddings",
            self.index.ntotal,
            self.embeddings.shape[1],
        )

    # ------------------------------------------------------------------
    # Artifact management
    # ------------------------------------------------------------------

    def _artifacts_exist(self) -> bool:
        required = [
            "embeddings.npy",
            "tag_embeddings.npy",
            "movies_enriched.parquet",
        ]
        return all(
            (ARTIFACTS_DIR / f"{_ARTIFACT_PREFIX}{f}").exists()
            for f in required
        )

    def _load_artifacts(self) -> None:
        logger.info("Loading precomputed two-stage retrieval artifacts …")
        p = ARTIFACTS_DIR / _ARTIFACT_PREFIX

        self.embeddings = np.load(f"{p}embeddings.npy")
        self.tag_embeddings = np.load(f"{p}tag_embeddings.npy")
        self.movies_enriched = pd.read_parquet(f"{p}movies_enriched.parquet")

    def _save_artifacts(self) -> None:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        p = ARTIFACTS_DIR / _ARTIFACT_PREFIX

        np.save(f"{p}embeddings.npy", self.embeddings)
        np.save(f"{p}tag_embeddings.npy", self.tag_embeddings)
        self.movies_enriched.to_parquet(
            f"{p}movies_enriched.parquet", index=False,
        )

        logger.info(
            "Two-stage retrieval artifacts saved to %s",
            ARTIFACTS_DIR,
        )

    # ------------------------------------------------------------------
    # Build pipeline (mirrors the notebook logic)
    # ------------------------------------------------------------------

    def _build_and_save(self) -> None:
        logger.info("Building two-stage retrieval model from scratch …")
        movies = pd.read_csv(DATA_DIR / "movies.csv")
        ratings = pd.read_csv(DATA_DIR / "ratings.csv")
        tags = pd.read_csv(DATA_DIR / "tags.csv")

        # --- Enrich movies with tags ---
        tags = tags.assign(tag=tags["tag"].str.lower().str.strip())
        agg_tags = (
            tags.groupby("movieId")["tag"]
            .apply(lambda x: ", ".join(sorted(set(x))))
            .reset_index()
            .rename(columns={"tag": "tags_combined"})
        )

        movies_enriched = movies.merge(agg_tags, on="movieId", how="left")
        movies_enriched["tags_combined"] = (
            movies_enriched["tags_combined"].fillna("")
        )
        movies_enriched["genres_clean"] = (
            movies_enriched["genres"]
            .str.replace("|", ", ", regex=False)
        )
        movies_enriched["combined_text"] = (
            "movie title : "
            + movies_enriched["title"]
            + " | movie genres : "
            + movies_enriched["genres_clean"]
            + " | movie tags : "
            + movies_enriched["tags_combined"]
        ).str.strip(" |")

        # --- Popularity scores (IMDB weighted rating) ---
        rating_stats = (
            ratings.groupby("movieId")
            .agg(avg_rating=("rating", "mean"), num_ratings=("rating", "count"))
            .reset_index()
        )
        C = rating_stats["avg_rating"].mean()
        m = rating_stats["num_ratings"].quantile(POPULARITY_QUANTILE)

        def _imdb_score(row):
            v, r = row["num_ratings"], row["avg_rating"]
            return (v / (v + m)) * r + (m / (v + m)) * C

        rating_stats["popularity_score"] = (
            rating_stats.apply(_imdb_score, axis=1)
        )
        pop_min = rating_stats["popularity_score"].min()
        pop_max = rating_stats["popularity_score"].max()
        rating_stats["popularity_norm"] = (
            (rating_stats["popularity_score"] - pop_min) / (pop_max - pop_min)
        )

        cols = ["movieId", "avg_rating", "num_ratings", "popularity_norm"]
        movies_enriched = movies_enriched.merge(
            rating_stats[cols], on="movieId", how="left",
        )
        movies_enriched["popularity_norm"] = (
            movies_enriched["popularity_norm"].fillna(0.0)
        )
        self.movies_enriched = movies_enriched

        # --- Encode movie descriptions ---
        texts = movies_enriched["combined_text"].tolist()
        logger.info("Encoding %d movie descriptions …", len(texts))
        self.embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            batch_size=ENCODING_BATCH_SIZE,
        ).astype(np.float32)
        faiss.normalize_L2(self.embeddings)

        # --- Encode tag texts ---
        tag_texts = movies_enriched["tags_combined"].tolist()
        self.tag_embeddings = self.model.encode(
            tag_texts,
            show_progress_bar=False,
            batch_size=ENCODING_BATCH_SIZE,
        ).astype(np.float32)
        faiss.normalize_L2(self.tag_embeddings)

        self._save_artifacts()

    def _build_faiss_index(self) -> None:
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        query: str,
        top_k: int = DEFAULT_RETRIEVAL_TOP_K,
        top_n: int = DEFAULT_RETRIEVAL_TOP_N,
    ) -> list[dict]:
        """Full two-stage pipeline: retrieve top_k → re-rank → return top_n."""
        q_emb = self.model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        # Stage 1: Retrieval
        scores, indices = self.index.search(q_emb, top_k)

        candidates = self.movies_enriched.iloc[indices[0]].copy()
        candidates["semantic_similarity"] = scores[0]

        # Stage 2: Ranking signals
        cand_tag_embs = self.tag_embeddings[indices[0]]
        candidates["tag_relevance"] = (cand_tag_embs @ q_emb.T).flatten()
        candidates["tag_relevance"] = candidates["tag_relevance"].clip(0, 1)
        candidates["popularity_score"] = candidates["popularity_norm"]

        w = RANKING_WEIGHTS
        candidates["final_score"] = (
            w["semantic_similarity"] * candidates["semantic_similarity"]
            + w["popularity_score"] * candidates["popularity_score"]
            + w["tag_relevance"] * candidates["tag_relevance"]
        )

        result = candidates.nlargest(
            top_n, "final_score",
        ).reset_index(drop=True)

        recommendations = []
        for rank, (_, row) in enumerate(result.iterrows(), 1):
            recommendations.append({
                "rank": rank,
                "movie_id": int(row["movieId"]),
                "title": row["title"],
                "genres": row["genres"],
                "final_score": round(
                    float(row["final_score"]), 4,
                ),
                "semantic_similarity": round(
                    float(row["semantic_similarity"]), 4,
                ),
                "popularity_score": round(
                    float(row["popularity_score"]), 4,
                ),
                "tag_relevance": round(
                    float(row["tag_relevance"]), 4,
                ),
            })

        return recommendations
