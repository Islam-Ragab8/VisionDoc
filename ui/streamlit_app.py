import os
import io
import json
import requests
import streamlit as st
from PIL import Image

# ─── Configuration ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionDoc",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Base URL (FastAPI Backend)
API_BASE = "http://localhost:8000/api"

# ─── Session State ───────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# ─── Styling — Bright & Vibrant ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* ── Global ──────────────────────────────────────────── */
    .stApp {
        background: linear-gradient(135deg, #faf5ff 0%, #eff6ff 40%, #f0fdf4 100%);
        color: #1e293b;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* ── Headers ─────────────────────────────────────────── */
    h1, h2, h3 {
        color: #1e293b !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
    }

    /* ── Brand ───────────────────────────────────────────── */
    .brand-text {
        background: linear-gradient(135deg, #7c3aed 0%, #2563eb 50%, #0d9488 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0;
        padding-bottom: 0.3rem;
    }
    .brand-subtitle {
        color: #64748b;
        font-size: 0.95rem;
        font-weight: 500;
        margin-bottom: 1.5rem;
    }

    /* ── Stat Cards ──────────────────────────────────────── */
    .stat-card {
        background: linear-gradient(135deg, #7c3aed 0%, #6366f1 100%);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        color: white;
        margin-bottom: 0.7rem;
        box-shadow: 0 4px 16px rgba(124, 58, 237, 0.25);
    }
    .stat-card .label {
        font-size: 0.75rem;
        opacity: 0.85;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .stat-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 2px;
    }

    /* ── Status Badges ───────────────────────────────────── */
    .status-online {
        display: inline-flex; align-items: center; gap: 6px;
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 6px 14px; border-radius: 20px;
        font-weight: 600; font-size: 0.82rem;
        box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
    }
    .status-offline {
        display: inline-flex; align-items: center; gap: 6px;
        background: linear-gradient(135deg, #f87171, #ef4444);
        color: white;
        padding: 6px 14px; border-radius: 20px;
        font-weight: 600; font-size: 0.82rem;
    }
    .status-loading {
        display: inline-flex; align-items: center; gap: 6px;
        background: linear-gradient(135deg, #fbbf24, #f59e0b);
        color: #1e293b;
        padding: 6px 14px; border-radius: 20px;
        font-weight: 600; font-size: 0.82rem;
    }

    /* ── Sidebar ─────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #faf5ff 0%, #ede9fe 100%) !important;
        border-right: 1px solid rgba(124, 58, 237, 0.1);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #4c1d95 !important;
    }

    /* ── Inputs ──────────────────────────────────────────── */
    .stTextInput input, .stTextArea textarea {
        background-color: #ffffff !important;
        border: 2px solid #e2e8f0 !important;
        color: #1e293b !important;
        border-radius: 10px !important;
        transition: all 0.3s ease;
        font-size: 0.95rem !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #7c3aed !important;
        box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.15) !important;
    }

    /* ── File Uploader ───────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border-radius: 12px;
        border: 2px dashed #c4b5fd;
        padding: 0.5rem;
    }

    /* ── Buttons ─────────────────────────────────────────── */
    .stButton>button {
        background: linear-gradient(135deg, #7c3aed 0%, #6366f1 50%, #2563eb 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.5rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35) !important;
        font-size: 0.9rem !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
    }

    /* ── Chat Bubbles ────────────────────────────────────── */
    .chat-user {
        background: linear-gradient(135deg, #ede9fe, #e0e7ff);
        border: 1px solid rgba(124, 58, 237, 0.2);
        border-radius: 16px 16px 2px 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        margin-left: 18%;
        color: #3730a3;
        font-weight: 500;
        box-shadow: 0 2px 8px rgba(124, 58, 237, 0.08);
    }
    .chat-bot {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px 16px 16px 2px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        margin-right: 18%;
        color: #334155;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    }

    /* ── Tabs ────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: transparent;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 10px 10px 0 0;
        color: #64748b;
        padding: 10px 24px;
        font-weight: 600;
        border: none;
        font-size: 0.95rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #ede9fe, #e0e7ff) !important;
        color: #7c3aed !important;
        border-bottom: 3px solid #7c3aed;
    }

    /* ── Result Cards ────────────────────────────────────── */
    .result-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 12px rgba(0, 0, 0, 0.04);
        border-left: 4px solid #7c3aed;
    }

    /* ── Section Headers ─────────────────────────────────── */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #4c1d95;
        margin-bottom: 0.3rem;
    }
    .section-desc {
        font-size: 0.88rem;
        color: #64748b;
        margin-bottom: 1.2rem;
    }

    /* ── Metrics ─────────────────────────────────────────── */
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 0.8rem;
        border-radius: 12px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    }
</style>
""", unsafe_allow_html=True)


# ─── Helper ──────────────────────────────────────────────────────────────────
def prepare_file(uploaded_file):
    return {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="brand-text">👁️ VisionDoc</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-subtitle">Multimodal RAG System</div>', unsafe_allow_html=True)

    st.divider()

    # System Status
    st.markdown("#### ⚡ System Status")
    try:
        res = requests.get(f"{API_BASE}/health", timeout=15)
        if res.status_code == 200:
            data = res.json()
            st.markdown('<span class="status-online">● Connected</span>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="stat-card">'
                f'<div class="label">Indexed Documents</div>'
                f'<div class="value">{data.get("documents_count", 0)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"📁 Collection: `{data.get('collection', 'N/A')}`")
        else:
            st.markdown('<span class="status-offline">✕ Error</span>', unsafe_allow_html=True)
    except requests.exceptions.ReadTimeout:
        st.markdown('<span class="status-loading">⏳ Starting up…</span>', unsafe_allow_html=True)
        st.caption("Backend is initializing. Refresh in a few seconds.")
    except requests.exceptions.ConnectionError:
        st.markdown('<span class="status-offline">✕ Offline</span>', unsafe_allow_html=True)
        st.caption("Start the server: `uvicorn app.main:app --port 8000`")

    st.divider()
    st.markdown(
        "Built with **Gemini Embedding 2** · **Gemini Flash** · **Qdrant** · **LangGraph**",
    )


# ─── Main Content ────────────────────────────────────────────────────────────

st.markdown('<div class="brand-text">Workspace</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="brand-subtitle">Upload documents, search your knowledge base, or analyze files directly.</div>',
    unsafe_allow_html=True,
)

tab_docs, tab_search, tab_analyze = st.tabs([
    "📂 Documents", "🔍 Search", "🖼️ Analyze & Chat"
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — DOCUMENTS (Upload, Index, Manage)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_docs:
    st.markdown('<div class="section-header">📤 Upload Documents</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Upload images or PDFs to index them into the vector database for RAG retrieval.</div>',
        unsafe_allow_html=True,
    )

    batch_files = st.file_uploader(
        "Drop your files here",
        type=["png", "jpg", "jpeg", "pdf"],
        accept_multiple_files=True,
        key="docs_upload",
    )

    if batch_files:
        st.info(f"📎 {len(batch_files)} file(s) selected")

    if st.button("Upload & Index 🚀", use_container_width=True, key="btn_index"):
        if not batch_files:
            st.warning("Please select at least one file.")
        else:
            with st.spinner(f"Indexing {len(batch_files)} file(s)…"):
                try:
                    files_payload = [
                        ("files", (f.name, f.getvalue(), f.type)) for f in batch_files
                    ]
                    res = requests.post(f"{API_BASE}/upload/batch", files=files_payload, timeout=600)
                    if res.status_code == 200:
                        data = res.json()
                        st.success(
                            f"✅ Indexed **{data.get('total_pages_indexed')}** page(s) "
                            f"from **{len(batch_files)}** file(s)."
                        )
                        with st.expander("View Details"):
                            st.json(data.get("details"))
                    else:
                        st.error(f"Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Connection failed: {str(e)}")

    st.divider()

    # Local folder indexing
    with st.expander("🗂️ Index from Server Directory"):
        img_dir = st.text_input("Absolute path to image directory:", value="data/invoices")
        if st.button("Index Directory", key="btn_dir_index"):
            with st.spinner("Indexing directory…"):
                try:
                    res = requests.post(f"{API_BASE}/index", json={"image_dir": img_dir}, timeout=600)
                    if res.status_code == 200:
                        st.success(res.json().get("message", "Done"))
                    else:
                        st.error(f"Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Connection failed: {str(e)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — SEARCH (RAG Query across indexed docs)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_search:
    st.markdown('<div class="section-header">🔍 Semantic Search</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Ask a question and the RAG pipeline will retrieve matching documents and generate an answer.</div>',
        unsafe_allow_html=True,
    )

    search_q = st.text_input(
        "Your question",
        placeholder="e.g. Show me the invoice from Apple…",
        key="search_input",
    )
    if st.button("Search 🔍", use_container_width=True, key="btn_search"):
        if not search_q:
            st.warning("Please enter a query.")
        else:
            with st.spinner("Retrieving & generating…"):
                try:
                    res = requests.post(
                        f"{API_BASE}/query",
                        json={"question": search_q},
                        timeout=60,
                    )
                    if res.status_code == 200:
                        data = res.json()
                        st.markdown(
                            f'<div class="result-card">'
                            f'<strong>📄 Answer</strong><br/><br/>{data.get("answer", "")}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        col_a, col_b = st.columns(2)
                        col_a.metric("Retrieved Docs", data.get("retrieved_count", 0))
                        src = data.get("source_document", "unknown")
                        if src and src != "unknown":
                            col_b.metric("Source", src)
                    else:
                        st.error(f"Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Connection failed: {str(e)}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — ANALYZE & CHAT (Direct doc interaction)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_analyze:
    st.markdown('<div class="section-header">🖼️ Analyze & Chat</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-desc">Upload a document and ask questions, get a summary, or have a full multi-turn conversation.</div>',
        unsafe_allow_html=True,
    )

    # File upload area
    analyze_file = st.file_uploader(
        "Upload Image or PDF",
        type=["png", "jpg", "jpeg", "pdf"],
        key="analyze_up",
    )

    if analyze_file:
        # Persist in session state for chat re-sends
        st.session_state.chat_context_file = {
            "name": analyze_file.name,
            "bytes": analyze_file.getvalue(),
            "type": analyze_file.type,
        }
        # Preview
        if not analyze_file.name.lower().endswith(".pdf"):
            st.image(analyze_file, caption="Preview", use_container_width=True)
        else:
            st.info(f"📄 PDF selected: **{analyze_file.name}**")
    elif "chat_context_file" not in st.session_state:
        st.session_state.chat_context_file = None

    if st.session_state.chat_context_file:
        st.caption(f"📌 Active document: **{st.session_state.chat_context_file['name']}**")

    st.divider()

    # Mode selector
    mode = st.radio(
        "What would you like to do?",
        ["💬 Ask a Question", "📝 Summarize", "🗨️ Multi-turn Chat"],
        horizontal=True,
        key="analyze_mode",
    )

    # ── Ask a Question ───────────────────────────────────────────────────
    if mode == "💬 Ask a Question":
        q = st.text_input("Your question about this document:", key="analyze_q")
        if st.button("Get Answer ✨", use_container_width=True, key="btn_ask"):
            if not st.session_state.chat_context_file:
                st.warning("Please upload a document first.")
            elif not q:
                st.warning("Please enter a question.")
            else:
                with st.spinner("Analyzing with Vision Model…"):
                    try:
                        cf = st.session_state.chat_context_file
                        res = requests.post(
                            f"{API_BASE}/ask",
                            files={"file": (cf["name"], cf["bytes"], cf["type"])},
                            data={"question": q},
                            timeout=300,
                        )
                        if res.status_code == 200:
                            st.markdown(
                                f'<div class="result-card">'
                                f'<strong>💡 Answer</strong><br/><br/>{res.json().get("answer", "")}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.error(f"Error {res.status_code}: {res.text}")
                    except Exception as e:
                        st.error(f"Connection failed: {str(e)}")

    # ── Summarize ────────────────────────────────────────────────────────
    elif mode == "📝 Summarize":
        if st.button("Generate Summary 📝", use_container_width=True, key="btn_sum"):
            if not st.session_state.chat_context_file:
                st.warning("Please upload a document first.")
            else:
                with st.spinner("Generating summary…"):
                    try:
                        cf = st.session_state.chat_context_file
                        res = requests.post(
                            f"{API_BASE}/summarize",
                            files={"file": (cf["name"], cf["bytes"], cf["type"])},
                            timeout=300,
                        )
                        if res.status_code == 200:
                            data = res.json()
                            st.success(f"Summarized {data.get('pages', 1)} page(s)")
                            st.markdown(
                                f'<div class="result-card">'
                                f'<strong>📝 Summary</strong><br/><br/>{data.get("summary", "")}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.error(f"Error {res.status_code}: {res.text}")
                    except Exception as e:
                        st.error(f"Connection failed: {str(e)}")

    # ── Multi-turn Chat ──────────────────────────────────────────────────
    elif mode == "🗨️ Multi-turn Chat":
        # Display history
        for msg in st.session_state.chat_history:
            css = "chat-user" if msg["role"] == "user" else "chat-bot"
            st.markdown(f'<div class="{css}">{msg["content"]}</div>', unsafe_allow_html=True)

        # Input
        chat_msg = st.chat_input("Ask a follow-up question…")
        if chat_msg:
            st.session_state.chat_history.append({"role": "user", "content": chat_msg})
            st.rerun()

        # Process last user message
        if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
            with st.spinner("Thinking…"):
                try:
                    history = st.session_state.chat_history[:-1]
                    files_payload = []
                    if st.session_state.chat_context_file:
                        cf = st.session_state.chat_context_file
                        files_payload.append(("file", (cf["name"], cf["bytes"], cf["type"])))

                    data_payload = {
                        "message": st.session_state.chat_history[-1]["content"],
                        "history": json.dumps(history),
                    }

                    res = requests.post(
                        f"{API_BASE}/chat",
                        data=data_payload,
                        files=files_payload if files_payload else None,
                        timeout=300,
                    )
                    if res.status_code == 200:
                        reply = res.json().get("reply", "No response.")
                        st.session_state.chat_history.append({"role": "assistant", "content": reply})
                        st.rerun()
                    else:
                        st.error(f"Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Connection failed: {str(e)}")

        if st.button("🗑️ Clear Chat", key="btn_clear"):
            st.session_state.chat_history = []
            st.rerun()
