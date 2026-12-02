import os
import streamlit as st
from dotenv import load_dotenv
from google import genai

from ingestion import extract_pages, chunk_pages
from embeddings import LocalEmbedder
from vector_store import TraceVectorStore
from reranker import TraceReranker

# ------------------------------------------------------------
# TRACE — Trustworthy Retrieval, Attribution & Context Engine
# Dashboard redesign: modern, rounded, lavender/black interface
# Core ingestion, hybrid retrieval, reranking and Gemini flows
# are preserved from the supplied working version.
# ------------------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="TRACE | Research Workspace",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- DESIGN -------------------------
st.markdown(
    """
    <style>
    :root {
        --ink: #17171d;
        --muted: #747486;
        --lavender: #efedff;
        --lavender-2: #e5e0ff;
        --paper: #ffffff;
        --line: #e7e5ef;
        --lime: #e9ff58;
        --purple: #7965e8;
        --pink: #f6e6ff;
        --blue: #e7f3ff;
        --shadow: 0 14px 36px rgba(35, 29, 70, .10);
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--lavender) !important;
        color: var(--ink) !important;
        font-family: Inter, "Segoe UI", Arial, sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stToolbar"] {
        right: 1rem;
    }

    .block-container {
        max-width: 1500px;
        padding: 1.15rem 1.7rem 2.4rem;
    }

    /* SIDEBAR / DOCUMENT LIBRARY */
    [data-testid="stSidebar"] {
        background: #f8f7ff !important;
        border-right: 1px solid #e3e0f0;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--ink);
    }

    .side-brand {
        display: inline-flex;
        align-items: center;
        gap: .55rem;
        background: var(--ink);
        color: white;
        border-radius: 13px;
        padding: .65rem .95rem;
        font-weight: 850;
        letter-spacing: .02em;
        font-size: 1.2rem;
        margin-bottom: .85rem;
    }

    .side-brand span {
        display: inline-block;
        background: var(--lime);
        color: var(--ink);
        border-radius: 7px;
        padding: .08rem .35rem;
        font-size: .68rem;
        letter-spacing: .08em;
    }

    .side-caption {
        color: var(--muted);
        font-size: .86rem;
        line-height: 1.55;
        margin-bottom: 1rem;
    }

    .side-section {
        font-size: .78rem;
        font-weight: 850;
        letter-spacing: .08em;
        text-transform: uppercase;
        margin: .5rem 0 .65rem;
    }

    /* TOP NAVIGATION */
    .top-nav {
        background: #17171d;
        color: #fff;
        border-radius: 18px;
        padding: .78rem 1.15rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 8px 22px rgba(20, 20, 30, .13);
        margin-bottom: 1.55rem;
    }

    .nav-logo {
        font-weight: 900;
        font-size: 1.25rem;
        letter-spacing: -.04em;
        white-space: nowrap;
    }

    .nav-logo span {
        color: var(--lime);
        font-size: .65rem;
        letter-spacing: .12em;
        margin-left: .35rem;
        vertical-align: middle;
    }

    .nav-items {
        color: #d9d8e2;
        font-size: .78rem;
        display: flex;
        gap: 1.35rem;
        align-items: center;
        justify-content: center;
        flex-wrap: wrap;
    }

    .nav-profile {
        color: #fff;
        font-size: .75rem;
        background: #30303a;
        border-radius: 30px;
        padding: .45rem .75rem;
        white-space: nowrap;
    }

    /* HERO SECTION */
    .hero-kicker {
        color: var(--purple);
        font-size: .72rem;
        font-weight: 900;
        letter-spacing: .15em;
        text-transform: uppercase;
        margin-bottom: .55rem;
    }

    .hero-title {
        color: var(--ink);
        font-size: clamp(2rem, 4vw, 3.15rem);
        line-height: 1.06;
        letter-spacing: -.055em;
        font-weight: 900;
        margin: 0 0 .55rem 0;
    }

    .hero-copy {
        color: var(--muted);
        font-size: 1rem;
        line-height: 1.55;
        max-width: 760px;
        margin-bottom: 1.25rem;
    }

    .hero-pill {
        display: inline-block;
        background: var(--lime);
        color: var(--ink);
        border-radius: 999px;
        padding: .35rem .75rem;
        font-size: .72rem;
        font-weight: 850;
        margin-bottom: .7rem;
    }

    /* METRIC CARDS */
    .metric-card {
        min-height: 126px;
        padding: 1.05rem 1.1rem;
        border: 1px solid rgba(35, 30, 60, .07);
        border-radius: 17px;
        box-shadow: 0 7px 20px rgba(40, 35, 70, .06);
        margin-bottom: .8rem;
    }

    .metric-lavender { background: #e7e2ff; }
    .metric-lime { background: #f0ff9b; }
    .metric-pink { background: #f8e7ff; }
    .metric-blue { background: #e3f2ff; }

    .metric-label {
        color: #5f5c70;
        font-size: .68rem;
        font-weight: 850;
        letter-spacing: .1em;
        text-transform: uppercase;
    }

    .metric-value {
        color: var(--ink);
        font-size: 2rem;
        font-weight: 900;
        line-height: 1.15;
        letter-spacing: -.04em;
        margin: .35rem 0 .18rem;
    }

    .metric-foot {
        color: #626174;
        font-size: .75rem;
        font-weight: 650;
    }

    /* WORKSPACE CARDS */
    .panel-heading {
        color: var(--ink);
        font-size: 1.15rem;
        font-weight: 850;
        letter-spacing: -.025em;
        margin: .2rem 0 .65rem;
    }

    .panel-subtitle {
        color: var(--muted);
        font-size: .83rem;
        margin-top: -.3rem;
        margin-bottom: .8rem;
    }

    .soft-panel {
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1rem 1.05rem;
        box-shadow: var(--shadow);
        margin-bottom: .9rem;
    }

    .active-model {
        background: #f5f2ff;
        border: 1px solid #e3dcff;
        border-radius: 16px;
        padding: .9rem 1rem;
        margin-top: .4rem;
    }

    .active-model .label {
        color: var(--muted);
        font-size: .67rem;
        text-transform: uppercase;
        font-weight: 850;
        letter-spacing: .1em;
    }

    .active-model .model {
        color: var(--ink);
        font-size: 1.02rem;
        font-weight: 850;
        margin-top: .25rem;
        overflow-wrap: anywhere;
    }

    /* BUTTONS - HIGH CONTRAST */
    .stButton > button,
    .stDownloadButton > button {
        background: #24232F !important;
        color: #FFFFFF !important;
        border: 2px solid var(--ink) !important;
        border-radius: 11px !important;
        font-weight: 800 !important;
        padding: .62rem 1rem !important;
        box-shadow: 0 5px 0 rgba(23, 23, 29, .18);
        transition: all .2s ease-in-out !important;
    }

    .stButton > button p,
    .stDownloadButton > button p {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: var(--lime) !important;
        color: var(--ink) !important;
        border-color: var(--ink) !important;
        transform: translateY(-2px);
        box-shadow: 0 7px 0 rgba(23, 23, 29, .15);
    }

    .stButton > button:hover p,
    .stDownloadButton > button:hover p {
        color: var(--ink) !important;
    }

    .stButton > button:focus-visible,
    .stDownloadButton > button:focus-visible {
        outline: 3px solid var(--purple) !important;
        outline-offset: 3px !important;
    }

    .stButton > button:disabled,
    .stDownloadButton > button:disabled {
        background: #D8D6E2 !important;
        color: #777481 !important;
        border-color: #D8D6E2 !important;
        opacity: 1 !important;
        cursor: not-allowed !important;
    }

    /* TEXT AREAS AND INPUTS */
    .stTextArea textarea,
    .stTextInput input {
        background: #fff !important;
        color: var(--ink) !important;
        border: 1px solid #dedbe9 !important;
        border-radius: 13px !important;
    }

    /* DROPDOWNS */
    div[data-baseweb="select"] > div {
        border-radius: 11px !important;
        border-color: #dedbe9 !important;
        background: #fff !important;
    }

    /* FILE UPLOADER */
    [data-testid="stFileUploader"] section {
        background: #fff !important;
        border: 1px dashed #b9b2d7 !important;
        border-radius: 13px !important;
    }

    /* EXPANDERS */
    [data-testid="stExpander"] {
        background: #fff !important;
        border: 1px solid var(--line) !important;
        border-radius: 13px !important;
        overflow: hidden;
    }

    /* TABS */
    [data-testid="stTabs"] button {
        font-weight: 800 !important;
    }

    /* METRICS */
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: .75rem;
    }

    /* DIVIDERS */
    hr {
        border-color: #dfdce9 !important;
    }

    /* FOOTER */
    .footer {
        color: #858296;
        font-size: .73rem;
        border-top: 1px solid #dedbe9;
        padding-top: .8rem;
        margin-top: 1.5rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- CONFIGURATION ---------------------
api_key = os.getenv("GEMINI_API_KEY", "").strip()
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

if not api_key:
    st.error("GEMINI_API_KEY is missing. Add it to your .env file and restart TRACE.")
    st.code("GEMINI_API_KEY=your_private_key\nGEMINI_MODEL=your_available_gemini_model")
    st.stop()

client = genai.Client(api_key=api_key)


@st.cache_resource
def get_embedder():
    return LocalEmbedder()


@st.cache_resource
def get_store():
    return TraceVectorStore()


@st.cache_resource
def get_reranker():
    return TraceReranker()


with st.spinner("Preparing TRACE's local retrieval engine..."):
    embedder = get_embedder()
    store = get_store()

# ---------------------- SIDEBAR LIBRARY ----------------------
with st.sidebar:
    st.markdown(
        '<div class="side-brand">⌕ TRACE <span>RESEARCH AI</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("### Your research library")
    st.markdown(
        '<div class="side-caption">Upload your documents once. TRACE indexes them locally, '
        'then retrieves relevant evidence when you ask a question.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-section">Document library</div>', unsafe_allow_html=True)

    uploads = st.file_uploader(
        "Add source files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Supports PDF, DOCX and TXT. Scanned PDFs without a text layer need OCR first.",
    )

    if st.button("＋ Process documents", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one document.")
        else:
            progress = st.progress(0)
            processed = 0
            for file_index, uploaded in enumerate(uploads):
                try:
                    pages = extract_pages(uploaded.name, uploaded.getvalue())
                    chunks = chunk_pages(pages)
                    if not chunks:
                        st.warning(f"No extractable text found in {uploaded.name}.")
                    else:
                        # Replace previously indexed content with the same filename.
                        store.delete_source(uploaded.name)
                        for start in range(0, len(chunks), 48):
                            batch = chunks[start:start + 48]
                            texts = [part["text"] for part in batch]
                            vectors = embedder.embed(texts)
                            metadata = [
                                {
                                    "source": uploaded.name,
                                    "chunk": int(part["chunk"]),
                                    "page": int(part["page"]) if part["page"] is not None else -1,
                                }
                                for part in batch
                            ]
                            ids = [
                                f"{uploaded.name}::chunk-{part['chunk']}"
                                for part in batch
                            ]
                            store.add(ids, texts, vectors, metadata)
                        st.success(f"Indexed {uploaded.name}: {len(chunks)} passages")
                        processed += 1
                except Exception as exc:
                    st.error(f"Could not process {uploaded.name}: {exc}")
                progress.progress((file_index + 1) / len(uploads))

            if processed:
                st.success("Document processing completed.")
                st.rerun()

    st.divider()
    st.markdown('<div class="side-section">Indexed sources</div>', unsafe_allow_html=True)
    sidebar_sources = store.list_sources()

    if sidebar_sources:
        for source, count in sidebar_sources:
            with st.container():
                st.markdown(f"**📄 {source}**")
                st.caption(f"{count} searchable passages")
                if st.button("Remove source", key=f"delete_{source}", use_container_width=True):
                    store.delete_source(source)
                    st.rerun()
    else:
        st.info("Your library is empty. Upload a document to get started.")

    st.divider()
    if st.button("Clear entire library", use_container_width=True):
        store.clear()
        st.rerun()

    st.caption("Local embeddings · ChromaDB storage")

# ------------------------ DASHBOARD --------------------------
source_rows = store.list_sources()
source_names = [name for name, _ in source_rows]
chunk_count = sum(count for _, count in source_rows)

st.markdown(
    """
    <div class="top-nav">
      <div class="nav-logo">TRACE <span>RESEARCH WORKSPACE</span></div>
      <div class="nav-items">
        <span>⌂ Workspace</span>
        <span>▤ Research Library</span>
        <span>⇄ Compare</span>
        <span>✧ Synthesis</span>
      </div>
      <div class="nav-profile">● Evidence-first AI</div>
    </div>
    """,
    unsafe_allow_html=True,
)

hero_left, hero_right = st.columns([3.2, 1])
with hero_left:
    st.markdown('<div class="hero-kicker">YOUR PRIVATE RESEARCH DESK</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Good research starts<br>with better questions.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Search across your documents, compare findings and discover '
        'research insights—with every answer connected to its supporting evidence.</div>',
        unsafe_allow_html=True,
    )
with hero_right:
    st.markdown(
        f"""
        <div class="active-model">
          <div class="label">Active generation model</div>
          <div class="model">✦ {model_name}</div>
          <div class="metric-foot">Gemini · answer generation</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Four dashboard summary cards
c1, c2, c3, c4 = st.columns(4)
metric_cards = [
    (c1, "DOCUMENT LIBRARY", f"{len(source_names):02d}", "Indexed documents", "metric-lavender"),
    (c2, "EVIDENCE STORE", f"{chunk_count:,}", "Searchable passages", "metric-lime"),
    (c3, "RETRIEVAL ENGINE", "HYBRID", "Dense + BM25 + reranking", "metric-pink"),
    (c4, "WORKFLOWS", "03", "Ask · Compare · Synthesize", "metric-blue"),
]
for col, label, value, foot, css in metric_cards:
    with col:
        st.markdown(
            f'<div class="metric-card {css}"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

if not source_names:
    st.markdown(
        '<div class="soft-panel"><div class="panel-heading">Welcome to your research workspace</div>'
        '<div class="panel-subtitle">Your document library is ready. Add PDF, DOCX or TXT files '
        'using the sidebar, then process them to begin asking questions.</div></div>',
        unsafe_allow_html=True,
    )
    st.info("No documents indexed yet. Upload and process at least one document from the sidebar.")
else:
    # Main workspace: functional tabs retained.
    tab_ask, tab_compare, tab_synthesis = st.tabs(
        ["✦  ASK TRACE", "⇄  COMPARE DOCUMENTS", "✧  RESEARCH SYNTHESIS"]
    )

    def run_trace(question, selected_sources, mode, top_k):
        if not question.strip():
            st.warning("Enter a question first.")
            return
        if not selected_sources:
            st.warning("Select at least one indexed source.")
            return

        with st.spinner("Searching your library with dense retrieval + BM25..."):
            q_vector = embedder.embed([question])[0]
            candidate_k = min(max(top_k * 4, 20), 40)
            candidates = store.search(
                q_vector,
                top_k=candidate_k,
                query_text=question,
                sources=selected_sources,
            )

        if not candidates:
            st.warning("No matching passages were found in the selected sources.")
            return

        with st.spinner("Reranking evidence with the local cross-encoder..."):
            reranker = get_reranker()
            ranked = reranker.rerank(
                question,
                candidates,
                top_k=len(candidates),
            )

        # Ensure multi-document workflows try to represent each selected source.
        if mode in ("compare", "synthesis") and len(selected_sources) > 1:
            chosen, seen = [], set()
            for source in selected_sources:
                match = next((item for item in ranked if item["source"] == source), None)
                if match:
                    chosen.append(match)
                    seen.add(match["id"])

            for item in ranked:
                if item["id"] not in seen and len(chosen) < top_k:
                    chosen.append(item)

            ranked = sorted(
                chosen[:top_k],
                key=lambda item: item["rerank_score"],
                reverse=True,
            )
        else:
            ranked = ranked[:top_k]

        context_parts = []
        for i, item in enumerate(ranked, 1):
            page = (
                f", page {item['page']}"
                if item.get("page", -1) and item["page"] > 0
                else ""
            )
            context_parts.append(
                f"[S{i}] Source: {item['source']}{page}, chunk {item['chunk']}\n{item['text']}"
            )
        context = "\n\n".join(context_parts)

        mode_instructions = {
            "ask": "Answer the user's question directly and accurately.",
            "compare": (
                "Compare the selected documents. Organize the response into similarities, "
                "differences, methods, findings, limitations and a balanced conclusion. "
                "Do not claim a comparison point unless retrieved evidence supports it."
            ),
            "synthesis": (
                "Synthesize recurring themes, research gaps, limitations, agreements and "
                "disagreements across the selected sources. Distinguish explicit statements "
                "from cautious inferences."
            ),
        }

        prompt = f"""You are TRACE, a trustworthy evidence-grounded research assistant.

MANDATORY RULES:
1. Use only the retrieved context below. Do not add outside facts.
2. Cite every substantive factual claim with exact labels [S1], [S2], etc.
3. Never invent sources, page numbers, quotations, methods, findings or citations.
4. If evidence is insufficient, clearly state what cannot be established.
5. If sources disagree, describe the disagreement and cite both sides.
6. Separate source-reported facts from synthesis or inference.
7. Mention source document names when useful.

TASK:
{mode_instructions[mode]}

USER REQUEST:
{question}

RETRIEVED EVIDENCE:
{context}

Write a clear, structured answer with source citations."""

        with st.spinner("Generating an evidence-grounded response with Gemini..."):
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )

        st.markdown('<div class="panel-heading">✦ TRACE ANSWER</div>', unsafe_allow_html=True)
        st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
        st.markdown(response.text or "Gemini returned an empty response.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel-heading">⌕ RETRIEVED EVIDENCE</div>', unsafe_allow_html=True)
        st.caption("Open a passage to inspect the exact text TRACE used to construct its answer.")
        for i, item in enumerate(ranked, 1):
            page_label = (
                f" · page {item['page']}"
                if item.get("page", -1) and item["page"] > 0
                else ""
            )
            title = (
                f"[S{i}] {item['source']}{page_label} · chunk {item['chunk']} · "
                f"rerank {item['rerank_score']:.3f} · hybrid {item['hybrid_score']:.3f} · "
                f"{item.get('retrieval', 'hybrid')}"
            )
            with st.expander(title):
                st.write(item["text"])

    with tab_ask:
        ask_left, ask_right = st.columns([2.7, 1])
        with ask_left:
            st.markdown('<div class="panel-heading">Ask your knowledge base</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-subtitle">Ask a question across your indexed research documents.</div>',
                unsafe_allow_html=True,
            )
            ask_question = st.text_area(
                "Your question",
                placeholder="Example: What methodology is used in the research paper?",
                height=145,
                key="ask_question",
                label_visibility="collapsed",
            )
            ask_submit = st.button("ASK TRACE  →", key="ask_submit", type="primary")
        with ask_right:
            st.markdown('<div class="panel-heading">Retrieval settings</div>', unsafe_allow_html=True)
            ask_sources = st.multiselect(
                "Search sources",
                options=source_names,
                default=source_names,
                key="ask_sources",
            )
            ask_k = st.slider("Evidence passages", 2, 10, 5, key="ask_k")
            st.markdown(
                f'<div class="active-model"><div class="label">Generation model</div>'
                f'<div class="model">{model_name}</div><div class="metric-foot">Answer generation</div></div>',
                unsafe_allow_html=True,
            )
        if ask_submit:
            try:
                run_trace(ask_question, ask_sources, "ask", ask_k)
            except Exception as exc:
                st.error(f"TRACE request failed: {exc}")
                st.info("Check the API key, model availability, network connection and Gemini quota.")

    with tab_compare:
        st.markdown('<div class="panel-heading">Compare documents side by side</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-subtitle">Compare research objectives, methods, findings, limitations and gaps.</div>',
            unsafe_allow_html=True,
        )
        compare_sources = st.multiselect(
            "Documents to compare",
            options=source_names,
            default=source_names[:min(2, len(source_names))],
            key="compare_sources",
        )
        compare_question = st.text_area(
            "Comparison request",
            value=(
                "Compare the research objectives, methodologies, key findings, limitations "
                "and research gaps in these documents."
            ),
            height=110,
            key="compare_question",
        )
        compare_k = st.slider("Evidence passages for comparison", 4, 12, 8, key="compare_k")
        if st.button("COMPARE DOCUMENTS  →", type="primary", key="compare_submit"):
            if len(compare_sources) < 2:
                st.warning("Select at least two documents for a cross-document comparison.")
            else:
                try:
                    run_trace(compare_question, compare_sources, "compare", compare_k)
                except Exception as exc:
                    st.error(f"Comparison failed: {exc}")
                    st.info("Check model availability, network connection and Gemini quota.")

    with tab_synthesis:
        st.markdown('<div class="panel-heading">Discover patterns across your research</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-subtitle">Identify recurring themes, limitations, contradictions and possible research gaps.</div>',
            unsafe_allow_html=True,
        )
        synthesis_sources = st.multiselect(
            "Sources for synthesis",
            options=source_names,
            default=source_names,
            key="synthesis_sources",
        )
        synthesis_question = st.text_area(
            "Synthesis request",
            value=(
                "Identify the major recurring themes, research gaps, limitations, agreements "
                "and disagreements across these sources. Cite each point."
            ),
            height=110,
            key="synthesis_question",
        )
        synthesis_k = st.slider("Evidence passages for synthesis", 4, 12, 8, key="synthesis_k")
        if st.button("GENERATE RESEARCH SYNTHESIS  →", type="primary", key="synthesis_submit"):
            try:
                run_trace(synthesis_question, synthesis_sources, "synthesis", synthesis_k)
            except Exception as exc:
                st.error(f"Synthesis failed: {exc}")
                st.info("Check model availability, network connection and Gemini quota.")

# ----------------------------- FOOTER -------------------------
st.markdown(
    '<div class="footer">TRACE · Local embeddings · ChromaDB · Hybrid retrieval (dense + BM25) · '
    'RRF fusion · Local cross-encoder reranking · Gemini evidence-grounded generation. '
    'Always verify important claims against the original documents.</div>',
    unsafe_allow_html=True,
)
