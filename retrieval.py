# retrieval function (with stopword filtering)
# BM25 IDF assigns very high scores to words that are rare in a recipe corpus.
# natural-language query prefixes like "Give me some..." contain words that
# almost never appear in recipe text, so they get huge IDF boosts and drown out
# the actual content keywords (e.g. "chicken"). filtering these stopwords first
# ensures BM25 scores only on semantically meaningful query terms.

import re as _re
import ast
import hashlib
import json
from collections.abc import Iterable
from itertools import chain
import numpy as np
import pandas as pd
import os
import pickle
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from fastembed import TextEmbedding
from paths import KB_DIR, BM25_PATH, CORPUS_PATH

# load index and corpus from disk
with open(BM25_PATH, 'rb') as f: bm25 = pickle.load(f)
corpus_df = pd.read_parquet(CORPUS_PATH)

_EMBEDDING_CACHE_DIR = KB_DIR / "dense_embeddings"
_EMBEDDING_MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge": (
        "BAAI/bge-small-en-v1.5",
        "Represent this sentence for searching relevant passages: ",
    ),
}
_EMBEDDING_DIMENSION = 384
_RRF_CANDIDATE_K = 100
_EMBEDDERS: dict[str, TextEmbedding] = {}

_STOPWORDS = set(ENGLISH_STOP_WORDS) | {
    "give", "recipe", "recipes", "meal", "meals", "dish", "dishes",
    'food', 'please', 'want', 'suggest', 'create', 'plan', 'prepare',
    'using', 'use', 'without', 'avoid', 'menu', 'course', 'courses', 'dinner', 'lunch', 'breakfast'
}


def _as_text(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
        if isinstance(parsed, (list, tuple)):
            return " ".join(str(item) for item in parsed)
        return str(parsed)
    return str(value)


_CORPUS_DOCUMENTS = [
    f"Title: {_as_text(title)}. Ingredients: {_as_text(ingredients)}"
    for title, ingredients in zip(corpus_df["Title"], corpus_df["Ingredients"])
]
_CORPUS_FINGERPRINT = hashlib.sha256()
for _document in _CORPUS_DOCUMENTS:
    _CORPUS_FINGERPRINT.update(_document.encode("utf-8"))
    _CORPUS_FINGERPRINT.update(b"\0")
_CORPUS_FINGERPRINT = _CORPUS_FINGERPRINT.hexdigest()


def _get_embedder(model_name: str) -> TextEmbedding:
    if model_name not in _EMBEDDERS:
        _EMBEDDERS[model_name] = TextEmbedding(model_name=model_name)
    return _EMBEDDERS[model_name]


def _embedding_cache_is_valid(
    cache_path: str,
    metadata_path: str,
    model_name: str,
) -> bool:
    try:
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
        embeddings = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return False

    return isinstance(metadata, dict) and (
        metadata.get("model_name") == model_name
        and metadata.get("corpus_fingerprint") == _CORPUS_FINGERPRINT
        and metadata.get("row_count") == len(_CORPUS_DOCUMENTS)
        and embeddings.shape == (len(_CORPUS_DOCUMENTS), _EMBEDDING_DIMENSION)
    )


def _load_or_create_embeddings(cache_key: str, model_name: str) -> np.ndarray:
    cache_path = str(_EMBEDDING_CACHE_DIR / f"{cache_key}.npy")
    metadata_path = str(_EMBEDDING_CACHE_DIR / f"{cache_key}.json")
    if _embedding_cache_is_valid(cache_path, metadata_path, model_name):
        return np.load(cache_path, mmap_mode="r", allow_pickle=False)

    _EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = str(_EMBEDDING_CACHE_DIR / f"{cache_key}.tmp.npy")
    embedder = _get_embedder(model_name)
    vectors = iter(embedder.embed(_CORPUS_DOCUMENTS))
    first_vector = next(vectors, None)
    if first_vector is None:
        raise ValueError("Cannot create embeddings for an empty recipe corpus.")

    first_vector = np.asarray(first_vector, dtype=np.float32)
    if first_vector.shape != (_EMBEDDING_DIMENSION,):
        raise ValueError(
            f"{model_name} returned {first_vector.size} dimensions; "
            f"expected {_EMBEDDING_DIMENSION}."
        )

    matrix = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(_CORPUS_DOCUMENTS), _EMBEDDING_DIMENSION),
    )
    written = 0
    for vector in chain((first_vector,), vectors):
        vector = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        matrix[written] = vector / norm if norm else vector
        written += 1
        if written > len(_CORPUS_DOCUMENTS):
            raise ValueError(f"{model_name} returned more vectors than corpus rows.")

    if written != len(_CORPUS_DOCUMENTS):
        raise ValueError(
            f"{model_name} returned {written} vectors for "
            f"{len(_CORPUS_DOCUMENTS)} recipe rows."
        )

    matrix.flush()
    del matrix
    os.replace(temporary_path, cache_path)

    temporary_metadata_path = f"{metadata_path}.tmp"
    with open(temporary_metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "model_name": model_name,
                "corpus_fingerprint": _CORPUS_FINGERPRINT,
                "row_count": len(_CORPUS_DOCUMENTS),
            },
            file,
        )
    os.replace(temporary_metadata_path, metadata_path)
    return np.load(cache_path, mmap_mode="r", allow_pickle=False)


def _top_indices(scores: np.ndarray, limit: int) -> np.ndarray:
    count = min(limit, scores.size)
    if count == 0:
        return np.empty(0, dtype=np.int64)
    candidate_indices = np.argpartition(scores, -count)[-count:]
    return candidate_indices[np.argsort(scores[candidate_indices])[::-1]]


def _rrf_fuse(
    rankings: Iterable[Iterable[int]],
    rrf_constant: int,
) -> dict[int, float]:
    fused_scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, corpus_index in enumerate(ranking, start=1):
            index = int(corpus_index)
            fused_scores[index] = fused_scores.get(index, 0.0) + (
                1.0 / (rrf_constant + rank)
            )
    return fused_scores


def retrieve_top_k(
    query: str,
    k: int = 5,
    rrf_constant: int = 60,
) -> pd.DataFrame:
    """
    Fuse BM25, MiniLM, and BGE-small rankings using Reciprocal Rank Fusion.
    Returns the top-k recipes with each source score and the fused RRF score.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if rrf_constant < 0:
        raise ValueError("rrf_constant cannot be negative.")

    raw_tokens = _re.sub(r"[^\w\s]", "", query.lower()).split()
    tokens = [t for t in raw_tokens if t not in _STOPWORDS]
    if not tokens:
        tokens = raw_tokens

    bm25_scores = bm25.get_scores(tokens)
    minilm_model, _ = _EMBEDDING_MODELS["minilm"]
    bge_model, bge_query_prefix = _EMBEDDING_MODELS["bge"]
    minilm_embeddings = _load_or_create_embeddings("minilm", minilm_model)
    bge_embeddings = _load_or_create_embeddings("bge_small", bge_model)

    minilm_query = np.asarray(
        next(_get_embedder(minilm_model).embed([query])),
        dtype=np.float32,   
    )
    bge_query = np.asarray(
        next(_get_embedder(bge_model).embed([bge_query_prefix + query])),
        dtype=np.float32,
    )
    minilm_query /= np.linalg.norm(minilm_query)
    bge_query /= np.linalg.norm(bge_query)

    minilm_scores = minilm_embeddings @ minilm_query
    bge_scores = bge_embeddings @ bge_query
    candidate_limit = max(_RRF_CANDIDATE_K, k)
    rankings = [
        _top_indices(bm25_scores, candidate_limit),
        _top_indices(minilm_scores, candidate_limit),
        _top_indices(bge_scores, candidate_limit),
    ]
    fused_scores = _rrf_fuse(rankings, rrf_constant)
    top_k_idx = sorted(
        fused_scores,
        key=lambda index: (
            -fused_scores[index],
            -bm25_scores[index],
            index,
        ),
    )[:k]

    results = corpus_df.iloc[top_k_idx][['Title', 'Ingredients', 'Recipe']].copy()
    results['bm25_score'] = bm25_scores[top_k_idx]
    results['minilm_score'] = minilm_scores[top_k_idx]
    results['bge_score'] = bge_scores[top_k_idx]
    results['rrf_score'] = [fused_scores[index] for index in top_k_idx]

    return results.reset_index(drop=True)

# if __name__ == "__main__":
#     # measure retrieval latency
#     sample_query = "Give me some chicken dinner recipes."
#     _ = retrieve_top_k(sample_query)       # warm-up
#     t0 = time.time()
#     sample_results = retrieve_top_k(sample_query)
#     latency_ms = (time.time() - t0) * 1000

#     print(f"Retrieval latency (sample)   : {latency_ms:.1f} ms")
#     print()
#     print(f"Top-5 results for: '{sample_query}'")
#     print(sample_results[['Title', 'bm25_score']].to_string())