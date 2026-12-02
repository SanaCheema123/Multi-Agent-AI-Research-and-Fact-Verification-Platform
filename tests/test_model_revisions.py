"""Verify pinned revisions reach model constructors without loading model weights."""

import pytest

from src.retrieval import search
from src.verification import nli

EMBEDDING_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
NLI_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"


@pytest.fixture(autouse=True)
def clear_model_loader_caches():
    loaders = (search._load_embedder, search._load_reranker, nli._load_model)
    for loader in loaders:
        loader.cache_clear()
    yield
    for loader in loaders:
        loader.cache_clear()


def test_embedding_loader_uses_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    calls = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            calls["model_name"] = model_name
            calls.update(kwargs)
            self.max_seq_length = 0

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeSentenceTransformer)

    search._load_embedder(True, EMBEDDING_REVISION)

    assert calls == {
        "model_name": "BAAI/bge-m3",
        "device": "cpu",
        "revision": EMBEDDING_REVISION,
        "local_files_only": True,
    }


def test_reranker_loader_uses_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    calls = {}

    class FakeCrossEncoder:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            calls["model_name"] = model_name
            calls.update(kwargs)

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)

    search._load_reranker(
        "cross-encoder/ms-marco-MiniLM-L-6-v2", True, RERANKER_REVISION
    )

    assert calls == {
        "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "device": "cpu",
        "max_length": 512,
        "revision": RERANKER_REVISION,
        "local_files_only": True,
    }


def test_nli_loaders_use_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    calls = []

    class FakeTokenizer:
        truncation_side = "right"

    class FakeModel:
        config = type("Config", (), {
            "id2label": {0: "entailment", 1: "contradiction", 2: "neutral"},
        })()

        def to(self, **kwargs: object):
            return self

        def float(self):
            return self

        def eval(self):
            return self

    def tokenizer_loader(model_name: str, **kwargs: object) -> FakeTokenizer:
        calls.append(("tokenizer", model_name, kwargs))
        return FakeTokenizer()

    def model_loader(model_name: str, **kwargs: object) -> FakeModel:
        calls.append(("model", model_name, kwargs))
        return FakeModel()

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", staticmethod(tokenizer_loader)
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        staticmethod(model_loader),
    )

    nli._load_model(
        "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", True, NLI_REVISION
    )

    assert calls == [
        ("tokenizer", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", {
            "revision": NLI_REVISION, "local_files_only": True,
        }),
        ("model", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", {
            "use_safetensors": True, "revision": NLI_REVISION, "local_files_only": True,
        }),
    ]
