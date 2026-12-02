import math
import re
from pathlib import Path

import chromadb

DB_DIR = Path(__file__).parent / "data" / "chroma"
COLLECTION_NAME = "trace_knowledge"


def _tokenize(text):
    return re.findall(r"[\w-]+", (text or "").lower())


def _bm25_scores(query, documents, k1=1.5, b=0.75):
    tokenized = [_tokenize(doc) for doc in documents]
    count = len(tokenized)
    if not count:
        return []

    lengths = [len(tokens) for tokens in tokenized]
    avg_length = sum(lengths) / max(count, 1)
    df = {}
    for tokens in tokenized:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1

    query_terms = _tokenize(query)
    output = []
    for tokens, length in zip(tokenized, lengths):
        tf = {}
        for term in tokens:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            doc_freq = df.get(term, 0)
            idf = math.log(1.0 + (count - doc_freq + 0.5) / (doc_freq + 0.5))
            norm = freq + k1 * (1.0 - b + b * length / max(avg_length, 1.0))
            score += idf * freq * (k1 + 1.0) / norm
        output.append(score)
    return output


class TraceVectorStore:
    """Persistent ChromaDB store with dense + BM25 hybrid retrieval and RRF."""

    def __init__(self):
        DB_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(DB_DIR))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, ids, texts, embeddings, metadatas):
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(self, query_vector, top_k=5, query_text=None, sources=None):
        total = self.collection.count()
        if total == 0:
            return []

        where = {"source": {"$in": list(sources)}} if sources else None
        # Apply the same source filter to dense and lexical retrieval.
        dense_kwargs = {
            "query_embeddings": [query_vector],
            "n_results": min(max(top_k * 3, top_k), total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            dense_kwargs["where"] = where
        dense = self.collection.query(**dense_kwargs)

        dense_rows = []
        ids = dense.get("ids", [[]])[0]
        docs = dense.get("documents", [[]])[0]
        metas = dense.get("metadatas", [[]])[0]
        distances = dense.get("distances", [[]])[0]

        for doc_id, text, meta, distance in zip(ids, docs, metas, distances):
            meta = meta or {}
            dense_rows.append({
                "id": doc_id,
                "text": text or "",
                "source": meta.get("source", "Unknown source"),
                "chunk": meta.get("chunk", -1),
                "page": meta.get("page", -1),
                "dense_similarity": max(0.0, 1.0 - float(distance)),
            })

        if not query_text:
            return [
                {**row, "score": row["dense_similarity"], "retrieval": "dense"}
                for row in dense_rows[:top_k]
            ]

        corpus_kwargs = {"include": ["documents", "metadatas"]}
        if where:
            corpus_kwargs["where"] = where
        corpus = self.collection.get(**corpus_kwargs)
        corpus_ids = corpus.get("ids", [])
        corpus_docs = corpus.get("documents", []) or []
        corpus_metas = corpus.get("metadatas", []) or []
        if not corpus_ids or not corpus_docs:
            return []

        lexical_scores = _bm25_scores(query_text, corpus_docs)
        lexical_order = sorted(
            range(len(corpus_ids)),
            key=lambda idx: lexical_scores[idx],
            reverse=True,
        )
        candidate_k = min(max(top_k * 3, top_k), len(corpus_ids))
        lexical_order = [idx for idx in lexical_order if lexical_scores[idx] > 0][:candidate_k]

        # Reciprocal Rank Fusion combines rank positions, not raw score scales.
        rrf_constant = 60
        fused = {}

        for rank, row in enumerate(dense_rows, 1):
            entry = fused.setdefault(row["id"], {
                **row, "rrf_score": 0.0, "dense_rank": None, "bm25_rank": None
            })
            entry["rrf_score"] += 1.0 / (rrf_constant + rank)
            entry["dense_rank"] = rank

        for rank, idx in enumerate(lexical_order, 1):
            doc_id = corpus_ids[idx]
            meta = corpus_metas[idx] or {}
            entry = fused.setdefault(doc_id, {
                "id": doc_id,
                "text": corpus_docs[idx] or "",
                "source": meta.get("source", "Unknown source"),
                "chunk": meta.get("chunk", -1),
                "page": meta.get("page", -1),
                "dense_similarity": 0.0,
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
            })
            entry["rrf_score"] += 1.0 / (rrf_constant + rank)
            entry["bm25_rank"] = rank

        ordered = sorted(fused.values(), key=lambda row: row["rrf_score"], reverse=True)[:top_k]
        max_rrf = ordered[0]["rrf_score"] if ordered else 1.0

        results = []
        for row in ordered:
            methods = []
            if row["dense_rank"] is not None:
                methods.append("dense")
            if row["bm25_rank"] is not None:
                methods.append("BM25")
            results.append({
                **{k: row[k] for k in ("id", "text", "source", "chunk", "page")},
                "score": row["rrf_score"] / max_rrf if max_rrf else 0.0,
                "retrieval": " + ".join(methods) or "hybrid",
                "dense_similarity": row["dense_similarity"],
                "dense_rank": row["dense_rank"],
                "bm25_rank": row["bm25_rank"],
            })
        return results

    def list_sources(self):
        data = self.collection.get(include=["metadatas"])
        counts = {}
        for meta in data.get("metadatas", []) or []:
            if not meta:
                continue
            source = meta.get("source", "Unknown source")
            counts[source] = counts.get(source, 0) + 1
        return sorted(counts.items())

    def delete_source(self, source):
        self.collection.delete(where={"source": source})

    def count(self):
        return self.collection.count()

    def clear(self):
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
