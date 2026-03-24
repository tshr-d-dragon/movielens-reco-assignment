import logging
import uvicorn

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from two_stage_retrieval import TwoStageRetrievalModel
from collaborative_filtering import CollaborativeFilteringModel
from config import (
    COLLAB_DEFAULT_TOP_N,
    DEFAULT_RETRIEVAL_TOP_N,
    SERVER_HOST,
    SERVER_PORT,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


two_stage_model = None
collab_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global two_stage_model, collab_model

    logger.info("Loading TwoStageRetrievalModel …")
    two_stage_model = TwoStageRetrievalModel()

    logger.info("Loading CollaborativeFilteringModel …")
    collab_model = CollaborativeFilteringModel()

    logger.info("All models loaded — server is ready")
    yield
    logger.info("Shutting down …")


app = FastAPI(
    title="MovieLens Recommendation API",
    description=(
        "Two recommendation endpoints powered by "
        "MovieLens ml-latest-small:\n\n"
        "1. **Two-Stage Retrieval + Ranking** — "
        "semantic search via Sentence-Transformers "
        "+ FAISS, re-ranked with popularity and "
        "tag-relevance signals.\n"
        "2. **User-User Collaborative Filtering** — "
        "cosine similarity on mean-centred "
        "rating vectors."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: bool


class TwoStageRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        examples=["funny animated kids movie"],
    )
    top_n: int = Field(
        DEFAULT_RETRIEVAL_TOP_N, ge=1, le=100,
    )


class TwoStageMovieOut(BaseModel):
    rank: int
    movie_id: int
    title: str
    genres: str
    final_score: float
    semantic_similarity: float
    popularity_score: float
    tag_relevance: float


class TwoStageResponse(BaseModel):
    query: str
    top_n: int
    recommendations: list[TwoStageMovieOut]


class CollabRequest(BaseModel):
    user_id: int = Field(..., examples=[11])
    top_n: int = Field(COLLAB_DEFAULT_TOP_N, ge=1, le=100)


class CollabMovieOut(BaseModel):
    rank: int
    movie_id: int
    title: str
    genres: str
    predicted_rating: float


class CollabResponse(BaseModel):
    user_id: int
    top_n: int
    recommendations: list[CollabMovieOut]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return HealthResponse(
        status="ok",
        models_loaded=two_stage_model is not None and collab_model is not None,
    )


@app.post(
    "/recommend/two-stage",
    response_model=TwoStageResponse,
    tags=["Two-Stage Retrieval"],
    summary="Semantic retrieval + multi-signal ranking",
)
async def two_stage_recommend(request: TwoStageRequest):
    if two_stage_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    if request.query is None or request.query == "":
        raise HTTPException(status_code=400, detail="Query is required in request body")

    logger.info(f"Incoming two-stage recommendation request: {request}")
    recommendations = two_stage_model.predict(
        query=request.query,
        top_n=request.top_n,
    )
    return TwoStageResponse(
        query=request.query,
        top_n=request.top_n,
        recommendations=recommendations,
    )


@app.post(
    "/recommend/collaborative",
    response_model=CollabResponse,
    tags=["Collaborative Filtering"],
    summary="User-user collaborative filtering recommendations",
)
async def collaborative_recommend(request: CollabRequest):
    if collab_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    if request.user_id is None or request.user_id == "":
        raise HTTPException(status_code=400, detail="User ID is required in request body")

    logger.info(f"Incoming collaborative recommendation request: {request}")
    try:
        recommendations = collab_model.predict(
            user_id=request.user_id,
            top_n=request.top_n,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return CollabResponse(
        user_id=request.user_id,
        top_n=request.top_n,
        recommendations=recommendations,
    )


if __name__ == "__main__":
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, reload=False)
