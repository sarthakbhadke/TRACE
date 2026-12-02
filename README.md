# TRACE — Trustworthy Retrieval, Attribution & Context Engine

TRACE is a local-first, multi-document research assistant. It extracts text from PDF, DOCX and TXT files, creates local embeddings, stores passages in ChromaDB, retrieves evidence with dense + BM25 hybrid search, fuses rankings with Reciprocal Rank Fusion (RRF), reranks candidates with a local cross-encoder, and asks Gemini to generate evidence-grounded responses.

## Capabilities

- PDF, DOCX and TXT ingestion
- Page-aware PDF metadata and overlapping text chunks
- Local embeddings using FastEmbed (`all-MiniLM-L6-v2`)
- Persistent ChromaDB vector storage
- Dense semantic retrieval
- BM25 keyword retrieval
- Reciprocal Rank Fusion (RRF)
- Local cross-encoder reranking
- Evidence labels `[S1]`, `[S2]`, etc. with source names and passage expanders
- Ask questions across one or more documents
- Compare selected documents
- Research synthesis: themes, gaps, limitations, agreements and disagreements

## Architecture

```text
PDF / DOCX / TXT
      |
Text extraction + chunking
      |
Local FastEmbed embeddings -----------+
      |                                |
Persistent ChromaDB                   |
      |                                |
Dense vector search                   |
      +---- BM25 keyword search -------+
                    |
              RRF fusion
                    |
           Candidate passages
                    |
       Local cross-encoder reranker
                    |
         Selected evidence [S1..Sn]
                    |
            Gemini generation
                    |
       Cited answer + inspectable evidence
```

## Windows setup (CMD)

1. Extract the project files into your existing `C:\PROJECTS\TRACE` folder.
2. Preserve your existing `.env`, `.venv`, `.git` and `data\chroma` folder.
3. If you do not already have a `.env`, copy `.env.example` to `.env` and add your Google AI Studio API key.
4. Activate the virtual environment:

```cmd
cd /d C:\PROJECTS\TRACE
.venv\Scripts\activate.bat
```

5. Install or update dependencies:

```cmd
python -m pip install -r requirements.txt
```

6. Compile-check the application:

```cmd
python -m py_compile app.py ingestion.py embeddings.py vector_store.py reranker.py
```

7. Launch:

```cmd
streamlit run app.py
```

## Configuration

`.env` must contain:

```env
GEMINI_API_KEY=your_private_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

The model name is configurable. If your Google AI Studio project does not have access to the configured model, set `GEMINI_MODEL` to a model currently available to your API key. Do not paste your API key into source code, screenshots, GitHub, or chat.

## Existing database compatibility

The application uses the same persistent database location and Chroma collection name as the TRACE MVP:

- Database folder: `data/chroma`
- Collection: `trace_knowledge`

The replacement `vector_store.py` is designed to reuse that collection. Do not delete `data/chroma` if you want to keep previously indexed documents. A ChromaDB schema migration is not intentionally performed.

## First-run downloads

FastEmbed downloads the local embedding and reranking model files the first time they are initialized. Internet access is needed for those downloads. Later runs use the local cache. On an 8 GB RAM laptop, process a modest number of documents at a time.

## Important limitations

- This is an academic MVP, not a production-secure multi-user service.
- Gemini receives retrieved text passages. Do not upload confidential or sensitive documents.
- Citation labels point to retrieved chunks; always inspect the original source before relying on important claims.
- DOCX and TXT files do not have reliable page numbers in this implementation.
- Scanned PDFs require OCR before ingestion.
- Retrieval scores are ranking signals, not calibrated probabilities or accuracy measures.
- Research-gap detection is evidence-based synthesis, not proof that a gap is novel in the entire literature.
- The BM25 implementation calculates scores over the currently selected indexed corpus at query time; very large corpora may need a dedicated search index.

## Evaluation

The `evaluation/metrics.py` module provides Precision@K, Recall@K and MRR helpers. To report performance academically, create a small manually judged query set with relevant chunk IDs and calculate metrics against it. Do not claim retrieval accuracy without a defined test set.

## Project structure

```text
TRACE/
├── app.py
├── ingestion.py
├── embeddings.py
├── vector_store.py
├── reranker.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── evaluation/
│   └── metrics.py
└── tests/
    └── test_metrics.py
```
