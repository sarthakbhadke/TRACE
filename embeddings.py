from fastembed import TextEmbedding


class LocalEmbedder:
    """CPU-friendly local sentence embeddings; no paid embedding API required."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name)

    def embed(self, texts):
        if not texts:
            return []
        return [vector.tolist() for vector in self.model.embed(texts)]
