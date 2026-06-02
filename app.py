import streamlit as st
from src.pdf_loader import load_pdf_from_bytes, split_documents
from src.embedder import EmbeddingManager
from src.vectorstore import VectorStore
from src.retriever import RAGRetriever
from src.llm import build_llm, generate_answer

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Chat",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

.stApp {
    background: #0a0a0f;
    color: #e8e8f0;
}

[data-testid="stSidebar"] {
    background: #0f0f1a;
    border-right: 1px solid #1e1e3a;
}

.main-header {
    text-align: center;
    padding: 2rem 0 1rem;
}
.main-header h1 {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
}
.main-header p {
    color: #6b7280;
    font-size: 1rem;
    font-family: 'JetBrains Mono', monospace;
}

.chat-user {
    background: #1a1a2e;
    border: 1px solid #2d2d5a;
    border-radius: 12px 12px 4px 12px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    margin-left: 15%;
    color: #e8e8f0;
}
.chat-assistant {
    background: #0f1a2e;
    border: 1px solid #1e3a5a;
    border-radius: 12px 12px 12px 4px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    margin-right: 15%;
    color: #e8e8f0;
}
.chat-label {
    font-size: 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    color: #6b7280;
    margin-bottom: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

.source-card {
    background: #111827;
    border: 1px solid #1f2937;
    border-left: 3px solid #a78bfa;
    border-radius: 6px;
    padding: 0.6rem 0.8rem;
    margin: 0.3rem 0;
    font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    color: #9ca3af;
}

.stat-chip {
    display: inline-block;
    background: #1a1a2e;
    border: 1px solid #2d2d5a;
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    color: #a78bfa;
    margin: 0.2rem;
}

.file-pill {
    background: #0f1a0f;
    border: 1px solid #1a3a1a;
    border-radius: 6px;
    padding: 0.4rem 0.8rem;
    font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    color: #34d399;
    margin: 0.2rem 0;
}

.stTextInput input {
    background: #111827 !important;
    border: 1px solid #2d2d5a !important;
    color: #e8e8f0 !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
}

.stButton button {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}

hr { border-color: #1e1e3a !important; }
.stSpinner { color: #a78bfa !important; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
def init_session():
    if "embedding_manager" not in st.session_state:
        with st.spinner("Loading embedding model..."):
            st.session_state.embedding_manager = EmbeddingManager()
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore()
    if "retriever" not in st.session_state:
        st.session_state.retriever = RAGRetriever(
            st.session_state.vector_store,
            st.session_state.embedding_manager
        )
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "llm" not in st.session_state:
        api_key = st.secrets["GROQ_API_KEY"]
        st.session_state.llm = build_llm(api_key)


init_session()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📂 Upload PDFs")

    uploaded_files = st.file_uploader(
        "Drop your PDFs here",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        if st.button("📥 Index PDFs", use_container_width=True):
            indexed = st.session_state.vector_store.get_indexed_files()
            new_files = [f for f in uploaded_files if f.name not in indexed]

            if not new_files:
                st.info("All files already indexed!")
            else:
                progress = st.progress(0)
                for i, pdf_file in enumerate(new_files):
                    with st.spinner(f"Processing {pdf_file.name}..."):
                        docs = load_pdf_from_bytes(pdf_file.read(), pdf_file.name)
                        chunks = split_documents(docs)
                        embeddings = st.session_state.embedding_manager.generate_embeddings(
                            [c.page_content for c in chunks]
                        )
                        st.session_state.vector_store.add_documents(chunks, embeddings)
                    progress.progress((i + 1) / len(new_files))
                st.success(f"✓ Indexed {len(new_files)} file(s)!")
                st.rerun()

    st.markdown("---")
    st.markdown("## 📚 Indexed Files")

    indexed_files = st.session_state.vector_store.get_indexed_files()
    doc_count = st.session_state.vector_store.count()

    if indexed_files:
        for f in indexed_files:
            st.markdown(f'<div class="file-pill">📄 {f}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="stat-chip">🗂 {doc_count} chunks</div>', unsafe_allow_html=True)
    else:
        st.markdown('<p style="color:#4b5563;font-size:0.85rem;">No files indexed yet.</p>', unsafe_allow_html=True)

    if indexed_files:
        st.markdown("---")
        if st.button("🗑 Clear All Data", use_container_width=True):
            st.session_state.vector_store.delete_collection()
            st.session_state.chat_history = []
            st.success("Cleared!")
            st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>PDF Chat</h1>
    <p>// ask anything about your documents</p>
</div>
""", unsafe_allow_html=True)

# Chat history display
chat_container = st.container()
with chat_container:
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="chat-user">
                <div class="chat-label">You</div>
                {msg["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="chat-assistant">
                <div class="chat-label">Assistant</div>
                {msg["content"]}
            </div>
            """, unsafe_allow_html=True)

            if msg.get("sources"):
                with st.expander(f"📎 {len(msg['sources'])} source(s) used", expanded=False):
                    for src in msg["sources"]:
                        score_pct = int(src['similarity_score'] * 100)
                        st.markdown(f"""
                        <div class="source-card">
                            📄 <b>{src['source_file']}</b> · Page {src['page']} · Match: {score_pct}%<br>
                            <span style="color:#6b7280">{src['content'][:200]}...</span>
                        </div>
                        """, unsafe_allow_html=True)

# ── Input ─────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
col1, col2 = st.columns([5, 1])

with col1:
    query = st.text_input(
        "Ask a question",
        placeholder="What does the document say about...?",
        label_visibility="collapsed",
        key="query_input"
    )
with col2:
    send = st.button("Send →", use_container_width=True)

if send and query:
    if st.session_state.vector_store.count() == 0:
        st.error("⚠️ Please upload and index at least one PDF first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": query})

        with st.spinner("Thinking..."):
            docs = st.session_state.retriever.retrieve(query, top_k=4)
            answer = generate_answer(st.session_state.llm, query, docs)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": docs
        })
        st.rerun()

# Empty state
if not st.session_state.chat_history:
    st.markdown("""
    <div style="text-align:center;padding:3rem;color:#374151;">
        <div style="font-size:3rem;margin-bottom:1rem;">📄</div>
        <p style="font-family:'JetBrains Mono',monospace;font-size:0.9rem;">
            1. Upload PDFs in the sidebar<br>
            2. Click "Index PDFs"<br>
            3. Start chatting!
        </p>
    </div>
    """, unsafe_allow_html=True)