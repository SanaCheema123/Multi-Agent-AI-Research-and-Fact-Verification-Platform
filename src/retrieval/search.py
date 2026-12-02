"""CPU retrieval and reranking for the supplied SciFact index."""

import json
from collections.abc import Sequence
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import Settings, load_settings
from src.inference import active_run, count_load, record, reuse
from src.schemas import Evidence

if TYPE_CHECKING:
    import faiss
    from numpy.typing import NDArray
    from sentence_transformers import CrossEncoder, SentenceTransformer

EXPECTED_CHUNKS = 21_651
EMBEDDING_DIM = 1024
EvidenceDict = dict[str, Any]


@lru_cache(maxsize=1)
def _corpus_abstracts(path: Path, signature: tuple[int, int]) -> dict[int, list[str]]:
    with path.open(encoding="utf-8") as stream:
        documents = (json.loads(line) for line in stream)
        return {
            doc["doc_id"]: doc["abstract"] for doc in documents
            if isinstance(doc, dict) and type(doc.get("doc_id")) is int
            and isinstance(doc.get("abstract"), list) and all(isinstance(s, str) for s in doc["abstract"])
        }


def _abstracts(path: Path) -> dict[int, list[str]]:
    try:
        return _corpus_abstracts(path, _file_signature(path))
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _load_artifacts(
    index_path: Path, chunks_path: Path
) -> tuple["faiss.IndexFlatIP", list[EvidenceDict]]:
    for path in (index_path, chunks_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing SciFact retrieval artifact: {path}")
    return _read_artifacts(
        index_path, chunks_path, _file_signature(index_path), _file_signature(chunks_path)
    )


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=1)
@count_load("faiss_loads")
def _read_artifacts(
    index_path: Path, chunks_path: Path, index_signature: tuple[int, int], chunks_signature: tuple[int, int]
) -> tuple["faiss.IndexFlatIP", list[EvidenceDict]]:
    try:
        import faiss
    except ModuleNotFoundError as error:
        if error.name != "faiss":
            raise
        raise RuntimeError("SciFact retrieval requires faiss-cpu from requirements.txt.") from error

    index = faiss.read_index(str(index_path))
    if not isinstance(index, faiss.IndexFlatIP) or index.d != EMBEDDING_DIM:
        raise ValueError(f"Expected a {EMBEDDING_DIM}-dimensional IndexFlatIP at {index_path}.")

    chunks = _read_chunk_metadata(chunks_path, chunks_signature)
    if not index.ntotal == len(chunks) == EXPECTED_CHUNKS:
        raise ValueError(
            f"Expected {EXPECTED_CHUNKS} vectors and chunks, "
            f"found {index.ntotal} vectors and {len(chunks)} chunks."
        )
    return index, chunks


def load_chunk_metadata(chunks_path: Path) -> list[EvidenceDict]:
    """Load the canonical chunk records in FAISS row order."""
    return _read_chunk_metadata(chunks_path, _file_signature(chunks_path))


@lru_cache(maxsize=1)
def _read_chunk_metadata(chunks_path: Path, signature: tuple[int, int]) -> list[EvidenceDict]:
    with chunks_path.open(encoding="utf-8") as file:
        chunks = json.load(file)
    if not isinstance(chunks, list):
        raise ValueError(f"Expected a JSON list of chunks at {chunks_path}.")
    for row, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or type(chunk.get("chunk_id")) is not int:
            raise ValueError(f"Invalid chunk metadata at row {row} in {chunks_path}.")
        if chunk["chunk_id"] != row:
            raise ValueError(f"Chunk ID {chunk['chunk_id']} does not match FAISS row {row}.")
        if (type(chunk.get("doc_id")) is not int or type(chunk.get("sent_start")) is not int
                or chunk["sent_start"] < 0
                or any(not isinstance(chunk.get(field), str) or not chunk[field].strip()
                       for field in ("title", "text"))):
            raise ValueError(f"Invalid source metadata at row {row}.")
    return chunks


@lru_cache(maxsize=1)
@count_load("embedding_model_loads")
def _load_embedder(local_only: bool, revision: str) -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        "BAAI/bge-m3", device="cpu", revision=revision, local_files_only=local_only
    )
    model.max_seq_length = 256
    return model


def embed_texts(texts: Sequence[str], *, settings: Settings) -> "NDArray":
    """Encode text with the same cached normalized BGE-M3 model as FAISS search."""
    if (settings.embedding_model_name, settings.embedding_max_seq_length) != ("BAAI/bge-m3", 256):
        raise ValueError("SciFact embeddings require BAAI/bge-m3 with max sequence length 256.")
    import numpy as np

    run = active_run.get()
    keys = [
        ("embedding", (settings.local_models_only, settings.embedding_model_revision, text))
        for text in texts
    ]
    missing = dict(zip(keys, texts)) if run is None else {
        key: text for key, text in zip(keys, texts, strict=True) if key not in run.exact
    }
    cache = {} if run is None else run.exact
    if missing:
        record("embedding_batches", (len(missing) + 3) // 4)
        encoded = _load_embedder(
            settings.local_models_only, settings.embedding_model_revision
        ).encode(
            list(missing.values()), batch_size=4, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )
        if encoded.shape != (len(missing), EMBEDDING_DIM) or not np.isfinite(encoded).all():
            raise ValueError("BGE-M3 returned invalid vectors.")
        cache.update(zip(missing, encoded, strict=True))
    record("embedding_reused", len(keys) - len(missing))
    vectors = np.stack([cache[key] for key in keys]) if keys else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    return vectors


@lru_cache(maxsize=1)
@count_load("reranker_model_loads")
def _load_reranker(model_name: str, local_only: bool, revision: str) -> "CrossEncoder":
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        model_name, device="cpu", max_length=512, revision=revision, local_files_only=local_only
    )


def search(
    query: str, k: int = 20, *, settings: Settings | None = None
) -> list[EvidenceDict]:
    """Return up to k chunk records in descending inner-product order."""
    query = query.strip()
    if not query or k < 1:
        raise ValueError("Search requires a non-empty query and k >= 1.")
    settings = settings or load_settings()
    index, chunks = _load_artifacts(settings.faiss_index_path, settings.chunks_path)
    vector = embed_texts([query], settings=settings)
    record("faiss_searches")
    scores, rows = index.search(vector, min(k, index.ntotal))
    abstracts = _abstracts(settings.scifact_data_dir / "corpus.jsonl")
    results = []
    for score, row in zip(scores[0], rows[0], strict=True):
        if not 0 <= row < len(chunks) or not isfinite(score):
            raise RuntimeError(f"FAISS returned an invalid row or score for row {row}.")
        item = chunks[row]
        start = item["sent_start"]
        sentences = abstracts.get(item["doc_id"], [])[start:start + 3]
        end = item.get("sent_end")
        if sentences and " ".join(sentences).strip() == item["text"]:
            end = start + len(sentences) - 1
        results.append(
            Evidence(
                **{**item, "sent_end": end}, evidence_id=f"chunk_{row}", retrieval_score=float(score)
            ).model_dump()
        )
    return results


def rerank(
    query: str,
    candidates: list[EvidenceDict],
    top_n: int = 5,
    *,
    settings: Settings | None = None,
) -> list[EvidenceDict]:
    """Rank query and passage pairs, or preserve retrieval order when disabled."""
    query = query.strip()
    if not query or top_n < 1:
        raise ValueError("Reranking requires a non-empty query and top_n >= 1.")
    settings = settings or load_settings()
    if not settings.use_reranker or not candidates:
        return candidates[:top_n]

    pairs = [(query, f"{item['title']}. {item['text']}") for item in candidates]
    def predict():
        record("reranker_batches", (len(pairs) + 3) // 4)
        return _load_reranker(
            settings.reranker_model_name, settings.local_models_only, settings.reranker_model_revision
        ).predict(
            pairs, batch_size=4, convert_to_numpy=True, show_progress_bar=False
        )

    scores = reuse(
        "reranker",
        (settings.reranker_model_name, settings.reranker_model_revision,
         settings.local_models_only, tuple(pairs)),
        predict,
    )
    if scores.shape != (len(candidates),) or not all(map(isfinite, scores)):
        raise ValueError("The reranker must return one finite relevance score per candidate.")
    ranked = [
        {**item, "rerank_score": float(score)}
        for item, score in zip(candidates, scores, strict=True)
    ]
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_n]
