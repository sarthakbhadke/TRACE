from fastembed.rerank.cross_encoder import TextCrossEncoder


class TraceReranker:
    """Local ONNX cross-encoder reranker. Scores are relevance logits, not probabilities."""

    def __init__(self, model_name="Xenova/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = TextCrossEncoder(model_name=model_name)

    def rerank(self, query, candidates, top_k=5):
        if not candidates:
            return []

        documents = [item["text"] for item in candidates]
        scores = list(self.model.rerank(query, documents))
        if len(scores) != len(candidates):
            raise RuntimeError("Reranker score count does not match candidate count.")

        ranked = []
        for item, score in zip(candidates, scores):
            row = dict(item)
            row["hybrid_score"] = float(item.get("score", 0.0))
            row["rerank_score"] = float(score)
            ranked.append(row)

        ranked.sort(key=lambda row: row["rerank_score"], reverse=True)
        return ranked[:top_k]
