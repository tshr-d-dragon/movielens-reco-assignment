# MovieLens Recommendation API

FastAPI service exposing two recommendation models on the [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/) dataset.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/recommend/two-stage` | Semantic retrieval + multi-signal ranking |
| `POST` | `/recommend/collaborative` | User-user collaborative filtering |

### Two-Stage Retrieval + Ranking

Mirrors production architectures (YouTube, Pinterest): a fast **FAISS** retrieval stage narrows 9,742 movies to 100 candidates, then a weighted scorer re-ranks by semantic similarity (0.40), IMDB-style popularity (0.30), and tag relevance (0.30).

```bash
curl -X POST http://localhost:8000/recommend/two-stage \
  -H "Content-Type: application/json" \
  -d '{"query": "funny animated kids movie", "top_n": 5}'
```

### Collaborative Filtering

Classic user-user CF on mean-centred rating vectors with cosine similarity and a minimum co-rated filter.

```bash
curl -X POST http://localhost:8000/recommend/collaborative \
  -H "Content-Type: application/json" \
  -d '{"user_id": 11, "top_n": 5}'
```

## Project Structure

```
├── app.py                       # FastAPI endpoints
├── two_stage_retrieval.py       # Two-stage model class
├── collaborative_filtering.py   # Collaborative filtering model class
├── config.py                    # All configurable constants
├── utils.py                     # Utility functions (data download)
├── data/
│   ├── ml-latest-small/         # Raw MovieLens CSVs (auto-downloaded)
│   └── artifacts/               # Precomputed model artifacts
├── Dockerfile
├── Makefile
├── requirements.txt
└── README.md
```

## Quick Start

### Local

```bash
pip install -r requirements.txt
make run-local            # or: python app.py
```

On first run, the service will:
1. Download the MovieLens dataset from GroupLens.
2. Precompute similarity matrices, FAISS indices, and embeddings.
3. Save artifacts to `data/artifacts/` for fast subsequent starts.

### Docker

```bash
make build
make run
make stop     # stop & remove container
```

## API Docs

Interactive Swagger UI available at `http://localhost:8000/docs` after starting the server.
