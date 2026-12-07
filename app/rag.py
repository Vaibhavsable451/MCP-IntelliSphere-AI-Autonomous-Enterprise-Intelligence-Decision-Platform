"""RAG knowledge base: Google embeddings + Pinecone (or local ChromaDB fallback), hybrid re-ranking, source attribution."""
from __future__ import annotations
import hashlib, io, re
from .config import get_settings


def read_file(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return [c for c in out if len(c) > 40]


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", s.lower()))


class KnowledgeBase:
    def __init__(self):
        self.s = get_settings()
        self.backend = "pinecone" if (self.s.pinecone_key and self.s.google_key) else "chroma"
        self._embedder = None
        self._index = None
        self._col = None
        self._pine_document_field = None
        self._pine_document_mode = None
        self._pine_document_dimension = None
        self._pine_namespace = "__default__"

    # ---------- embeddings ----------
    def _embed(self, texts: list[str]) -> list[list[float]]:
        from google import genai
        from google.genai import types
        if self._embedder is None:
            self._embedder = genai.Client(api_key=self.s.google_key)
        vecs = []
        for i in range(0, len(texts), 50):
            r = self._embedder.models.embed_content(
                model=self.s.google_embed_model, contents=texts[i:i + 50],
                config=types.EmbedContentConfig(output_dimensionality=self.s.embed_dim))
            vecs += [e.values for e in r.embeddings]
        return vecs

    # ---------- stores ----------
    @staticmethod
    def _pine_field_config(field):
        if isinstance(field, dict):
            return field
        import msgspec
        if isinstance(field, msgspec.Struct):
            return msgspec.to_builtins(field)
        return {}

    def _pine_document_schema(self, description):
        schema = getattr(description, "schema", None)
        fields = getattr(schema, "fields", None)
        if fields is None and isinstance(schema, dict):
            fields = schema.get("fields")
        if not fields:
            return None

        configs = {name: self._pine_field_config(field) for name, field in fields.items()}
        for name, field in configs.items():
            if field.get("type") == "string" and field.get("embed") is not None:
                return name, "embed", None
        for name, field in configs.items():
            if field.get("type") == "dense_vector":
                return name, "dense_vector", field.get("dimension")
        for name, field in configs.items():
            if field.get("type") == "string" and field.get("full_text_search") is not None:
                return name, "text", None
        return None

    def _pine(self):
        if self._index is None:
            from pinecone import Pinecone, ServerlessSpec
            pc = Pinecone(api_key=self.s.pinecone_key)
            names = [i["name"] for i in pc.list_indexes()]
            if self.s.pinecone_index not in names:
                pc.create_index(self.s.pinecone_index, dimension=self.s.embed_dim, metric="cosine",
                                spec=ServerlessSpec(cloud=self.s.pinecone_cloud, region=self.s.pinecone_region))
            description = pc.describe_index(self.s.pinecone_index)
            if not description.host:
                raise RuntimeError(f"Pinecone index {self.s.pinecone_index!r} is not ready.")
            document_schema = self._pine_document_schema(description)
            if document_schema:
                self._pine_document_field, self._pine_document_mode, self._pine_document_dimension = document_schema
            self._index = pc.index(host=description.host)
        return self._index

    def _chroma(self):
        if self._col is None:
            import chromadb
            self._col = chromadb.PersistentClient(path="chroma_db").get_or_create_collection(
                "intellisphere", metadata={"hnsw:space": "cosine"})
        return self._col

    # ---------- API ----------
    def ingest(self, name: str, text: str) -> int:
        chunks = chunk_text(text)
        if not chunks:
            return 0
        ids = [hashlib.md5(f"{name}-{i}-{c[:40]}".encode()).hexdigest() for i, c in enumerate(chunks)]
        metas = [{"source": name, "chunk": i, "text": c} for i, c in enumerate(chunks)]
        if self.backend == "pinecone":
            idx = self._pine()
            if self._pine_document_mode:
                if self._pine_document_mode == "dense_vector":
                    if self._pine_document_dimension and self._pine_document_dimension != self.s.embed_dim:
                        raise ValueError(
                            f"Pinecone field {self._pine_document_field!r} expects "
                            f"{self._pine_document_dimension}-dimensional vectors, but the configured "
                            f"embedding dimension is {self.s.embed_dim}."
                        )
                    vecs = self._embed(chunks)
                else:
                    vecs = None

                documents = []
                for i, (doc_id, meta) in enumerate(zip(ids, metas)):
                    document = {"_id": doc_id, **meta}
                    if self._pine_document_mode == "dense_vector":
                        document[self._pine_document_field] = vecs[i]
                    else:
                        document[self._pine_document_field] = meta["text"]
                    documents.append(document)
                for i in range(0, len(documents), 100):
                    idx.documents.upsert(
                        namespace=self._pine_namespace,
                        documents=documents[i:i + 100],
                    )
            else:
                vecs = self._embed(chunks)
                for i in range(0, len(ids), 100):
                    idx.upsert(vectors=[{"id": a, "values": v, "metadata": m}
                                        for a, v, m in zip(ids[i:i+100], vecs[i:i+100], metas[i:i+100])])
        else:
            col = self._chroma()
            kw = {"embeddings": self._embed(chunks)} if self.s.google_key else {}
            col.upsert(ids=ids, documents=chunks, metadatas=[{"source": name, "chunk": i} for i in range(len(chunks))], **kw)
        return len(chunks)

    def count(self) -> int:
        if self.backend == "pinecone":
            idx = self._pine()
            if self._pine_document_mode:
                from pinecone.errors.exceptions import NotFoundError
                try:
                    return idx.describe_namespace(name=self._pine_namespace).record_count
                except NotFoundError:
                    return 0
            return self._pine().describe_index_stats().get("total_vector_count", 0)
        return self._chroma().count()

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not query.strip():
            raise ValueError("Search query cannot be empty")
        if not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50")
        hits = []
        if self.backend == "pinecone":
            idx = self._pine()
            if self._pine_document_mode:
                if self._pine_document_mode == "dense_vector":
                    if self._pine_document_dimension and self._pine_document_dimension != self.s.embed_dim:
                        raise ValueError(
                            f"Pinecone field {self._pine_document_field!r} expects "
                            f"{self._pine_document_dimension}-dimensional vectors, but the configured "
                            f"embedding dimension is {self.s.embed_dim}."
                        )
                    score_by = {
                        "type": "dense_vector",
                        "fields": [self._pine_document_field],
                        "values": self._embed([query])[0],
                    }
                else:
                    score_by = {
                        "type": self._pine_document_mode,
                        "fields": [self._pine_document_field],
                        "query": query,
                    }
                r = idx.documents.search(
                    namespace=self._pine_namespace,
                    top_k=k * 2,
                    score_by=[score_by],
                    include_fields=["text", "source", "chunk"],
                )
                for match in r.matches:
                    if isinstance(match, dict):
                        get = match.get
                        score = match.get("_score", match.get("score", 0))
                    else:
                        get = match.get
                        score = match.score or 0
                    hits.append({
                        "text": get("text"),
                        "source": get("source"),
                        "score": score,
                    })
            else:
                r = idx.query(vector=self._embed([query])[0], top_k=k * 2, include_metadata=True)
                hits = [{"text": m.metadata["text"], "source": m.metadata["source"], "score": m.score}
                        for m in r.matches]
        else:
            col = self._chroma()
            if col.count() == 0:
                return []
            kw = {"query_embeddings": self._embed([query])} if self.s.google_key else {"query_texts": [query]}
            r = col.query(n_results=min(k * 2, col.count()), **kw)
            hits = [{"text": d, "source": m["source"], "score": 1 - dist}
                    for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]
        q = _tokens(query)   # hybrid re-rank: dense score + keyword overlap
        for h in hits:
            h["score"] = round(0.75 * h["score"] + 0.25 * len(q & _tokens(h["text"])) / max(len(q), 1), 4)
        return sorted(hits, key=lambda h: -h["score"])[:k]

    def answer(self, llm, question: str, k: int = 5, min_score: float = 0.0) -> dict:
        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1")
        hits = self.search(question, k)
        hits = [hit for hit in hits if hit["score"] >= min_score]
        ctx = "\n\n".join(f"[{i+1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
        prompt = (f"Answer using ONLY the context. Cite sources like [1]. If the context is insufficient, say so.\n\n"
                  f"Context:\n{ctx}\n\nQuestion: {question}")
        message = "No indexed passages meet this relevance threshold." if not hits else llm.chat(prompt)
        return {"answer": message, "sources": hits}
