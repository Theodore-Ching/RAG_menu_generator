# RAG_menu_generator

## Setup

Install the project dependencies into the active environment:

```bash
python -m pip install -r requirements.txt
```

## Retrieval

Recipe retrieval fuses BM25, `sentence-transformers/all-MiniLM-L6-v2`, and
`BAAI/bge-small-en-v1.5` rankings with Reciprocal Rank Fusion. The first
retrieval call downloads the embedding models and creates local vector caches
under `knowledge_base/dense_embeddings/`; later calls reuse those caches.
Caches are rebuilt automatically when the indexed title or ingredients change.