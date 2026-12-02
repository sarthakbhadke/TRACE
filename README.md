# TRACE: Trustworthy Retrieval, Attribution & Context Engine

TRACE is a local-first research assistant for your own documents. Upload PDF, DOCX or TXT files, ask questions, and get answers where every claim points back to a retrieved passage you can inspect.

Embeddings, the vector store and the retrieval pipeline all run on your machine. Only the retrieved passages and your question are sent to Gemini to write the final answer.

![TRACE dashboard](docs/images/dashboard.png)

## What it does

- **Ingests** PDF, DOCX and TXT files, keeping page numbers for PDFs.
- **Indexes** overlapping text chunks with local FastEmbed embeddings (`all-MiniLM-L6-v2`) in a persistent ChromaDB store.
- **Retrieves** with dense semantic search and BM25 keyword search, merged by Reciprocal Rank Fusion (RRF).
- **Reranks** the merged candidates with a local cross-encoder (`ms-marco-MiniLM-L-6-v2`).
- **Answers** with Gemini using a grounded prompt that asks for `[S1]`, `[S2]` source citations and an explicit statement when the evidence is missing.
- **Shows its work**: each answer comes with the retrieved passages, their source file, page, chunk, rerank score and retrieval method.
- **Three workflows**: Ask, Compare Documents, and Research Synthesis.

## How it works

```text
PDF / DOCX / TXT
      |
Text extraction + chunking (1100 chars, 160 overlap)
      |
FastEmbed embeddings --> ChromaDB (persistent, cosine)
      |
Query --> dense search + BM25 --> RRF fusion --> cross-encoder rerank
      |
Top evidence passages [S1..Sn]
      |
Gemini answer with citations
      |
Streamlit UI: answer + inspectable evidence
```

## Quick start

You need Python 3.10 or newer (developed on Python 3.13) and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

**1. Clone and enter the project**

```bash
git clone https://github.com/sarthakbhadke/TRACE.git
cd TRACE
```

**2. Create a virtual environment and install dependencies**

Windows (CMD):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**3. Add your API key**

Copy `.env.example` to `.env` and fill in your key:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

`GEMINI_MODEL` is configurable. If your key does not have access to that model, set it to any Gemini model your account can use. Never commit `.env`; it is already in `.gitignore`.

**4. Run**

```bash
streamlit run app.py
```

Open `http://localhost:8501`, upload documents in the sidebar, click **Process documents**, then ask a question.

The first run downloads the embedding and reranking models, so it needs an internet connection and takes a little longer. Later runs use the local cache.

## Project structure

```text
TRACE/
├── app.py              Streamlit UI and the retrieve -> rerank -> generate pipeline
├── ingestion.py        Text extraction and chunking
├── embeddings.py       Local FastEmbed embedder
├── vector_store.py     ChromaDB store, BM25, dense search and RRF fusion
├── reranker.py         Local cross-encoder reranker
├── requirements.txt
├── .env.example
├── evaluation/
│   ├── metrics.py          Precision@K, Recall@K, MRR helpers
│   └── inspect_corpus.py   Exports indexed chunks to CSV for labelling
└── tests/
    └── test_metrics.py     Unit tests for the metric helpers
```

Run the metric tests from the project root:

```bash
python -m unittest tests.test_metrics
```

## Evaluation status

The retrieval metric helpers (Precision@K, Recall@K, MRR) and a corpus export script are in `evaluation/`. A labelled benchmark comparing dense-only, BM25-only, hybrid and hybrid + rerank retrieval has **not been run yet**, so this project makes no accuracy claims. The scores shown in the UI are ranking signals, not probabilities of an answer being correct.

## Limitations

- **Not formally benchmarked.** Testing so far is manual: a handful of documents and representative questions.
- **Insufficient-evidence behaviour is prompt-based.** The model is instructed to say when the documents do not answer a question, but there is no score threshold enforcing it.
- **Citations show which passage was retrieved, not that a claim is verified.** Check important claims against the source.
- **Scanned PDFs need OCR first.** Tables and multi-column layouts may extract poorly.
- **DOCX and TXT files have no page numbers.**
- **BM25 is computed over the selected sources at query time.** This is fine for small collections but would need a dedicated index at scale.
- **Single-user local app.** No authentication or access control.
- **Privacy:** retrieved passages are sent to the Gemini API. Do not upload confidential documents unless you are comfortable with that.

## Roadmap

- Labelled retrieval benchmark and published results
- Score-based abstention for questions the documents cannot answer
- Claim-level citation checking
- OCR for scanned PDFs
- Retry and error handling for API outages

## Tech stack

Python, Streamlit, ChromaDB, FastEmbed, PyMuPDF, python-docx, Google Gen AI SDK (Gemini).

## Author

Sarthak Bhadke, MCA, Amity University Rajasthan. Built as an MCA minor project on evidence-grounded retrieval-augmented generation.
