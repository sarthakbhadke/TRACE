import csv
from pathlib import Path

from vector_store import TraceVectorStore

store = TraceVectorStore()

data = store.collection.get(
    include=["documents", "metadatas"]
)

output_dir = Path("evaluation/results")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "corpus_chunks.csv"

with open(output_file, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "chunk_id",
        "source",
        "chunk",
        "page",
        "text"
    ])

    for chunk_id, text, metadata in zip(
        data["ids"],
        data["documents"],
        data["metadatas"]
    ):

        metadata = metadata or {}

        writer.writerow([
            chunk_id,
            metadata.get("source", ""),
            metadata.get("chunk", -1),
            metadata.get("page", -1),
            text or ""
        ])

print("Corpus inspection completed!")
print("Documents:", len(store.list_sources()))
print("Total passages:", len(data["ids"]))
print("Exported to:", output_file)