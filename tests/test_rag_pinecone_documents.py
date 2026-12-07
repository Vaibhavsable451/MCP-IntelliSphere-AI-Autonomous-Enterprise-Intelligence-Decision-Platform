from types import SimpleNamespace

from app.rag import KnowledgeBase
from pinecone.models.indexes.schema import DenseVectorField, FieldEmbedConfig, StringField


class FakeDocuments:
    def __init__(self):
        self.upserts = []
        self.searches = []

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)

    def search(self, **kwargs):
        self.searches.append(kwargs)
        return SimpleNamespace(matches=[
            {"text": "A test document chunk with searchable content.", "source": "sample.pdf", "_score": 0.8}
        ])


class FakePineconeIndex:
    def __init__(self):
        self.documents = FakeDocuments()
        self.namespace = SimpleNamespace(record_count=1)

    def describe_namespace(self, *, name):
        assert name == "__default__"
        return self.namespace


def build_kb(monkeypatch, mode, field, field_name="chunk_text"):
    settings = SimpleNamespace(
        pinecone_key="test-key",
        google_key="test-key",
        pinecone_index="test-index",
        pinecone_cloud="aws",
        pinecone_region="us-east-1",
        embed_dim=768,
    )
    monkeypatch.setattr("app.rag.get_settings", lambda: settings)
    kb = KnowledgeBase()
    index = FakePineconeIndex()
    description = SimpleNamespace(
        host="https://test-index.svc.pinecone.io",
        schema=SimpleNamespace(fields={field_name: field}),
    )
    client = SimpleNamespace(
        list_indexes=lambda: [{"name": "test-index"}],
        describe_index=lambda name: description,
        index=lambda *, host: index,
    )

    import pinecone

    monkeypatch.setattr(pinecone, "Pinecone", lambda **kwargs: client)
    kb._index = None
    kb._pine_document_mode = None
    kb._pine_document_field = None
    kb._pine_document_dimension = None
    assert mode in ("embed", "dense_vector", "text")
    return kb, index


def test_document_index_uses_documents_api_for_integrated_embedding(monkeypatch):
    kb, index = build_kb(
        monkeypatch,
        "embed",
        StringField(embed=FieldEmbedConfig(model="test-model")),
    )
    monkeypatch.setattr(kb, "_embed", lambda texts: (_ for _ in ()).throw(AssertionError("unexpected embedding")))

    assert kb.ingest("sample.pdf", "A test document chunk with searchable content.") == 1
    stored = index.documents.upserts[0]
    assert stored["namespace"] == "__default__"
    assert stored["documents"][0]["chunk_text"] == "A test document chunk with searchable content."

    hits = kb.search("explain the test document")
    assert hits[0]["source"] == "sample.pdf"
    assert index.documents.searches[0]["score_by"] == [
        {"type": "embed", "fields": ["chunk_text"], "query": "explain the test document"}
    ]
    assert kb.count() == 1


def test_document_index_uses_dense_vector_field_and_dimension(monkeypatch):
    kb, index = build_kb(
        monkeypatch,
        "dense_vector",
        DenseVectorField(dimension=768, metric="cosine"),
        field_name="embedding",
    )
    monkeypatch.setattr(kb, "_embed", lambda texts: [[0.1] * 768])

    assert kb.ingest("sample.pdf", "A test document chunk with searchable content.") == 1
    assert len(index.documents.upserts[0]["documents"][0]["embedding"]) == 768

    hits = kb.search("explain the test document")
    assert hits[0]["text"] == "A test document chunk with searchable content."
    assert index.documents.searches[0]["score_by"][0]["type"] == "dense_vector"
    assert index.documents.searches[0]["score_by"][0]["fields"] == ["embedding"]


def test_pinecone_document_field_dimension_mismatch_fails_clearly(monkeypatch):
    kb, _ = build_kb(
        monkeypatch,
        "dense_vector",
        DenseVectorField(dimension=1536, metric="cosine"),
        field_name="embedding",
    )

    try:
        kb.ingest("sample.pdf", "A test document chunk with searchable content.")
    except ValueError as exc:
        assert "expects 1536-dimensional vectors" in str(exc)
    else:
        raise AssertionError("Expected a clear dimension mismatch error")


def test_answer_filters_sources_by_minimum_score(monkeypatch):
    kb, _ = build_kb(
        monkeypatch,
        "embed",
        StringField(embed=FieldEmbedConfig(model="test-model")),
    )
    monkeypatch.setattr(kb, "_embed", lambda texts: [[0.1] * 768 for _ in texts])
    kb.ingest("sample.pdf", "A test document chunk with searchable content.")

    class UnexpectedLLM:
        def chat(self, prompt):
            raise AssertionError("LLM should not receive filtered-out passages")

    result = kb.answer(UnexpectedLLM(), "test document", min_score=0.9)
    assert result["sources"] == []
    assert "threshold" in result["answer"]
