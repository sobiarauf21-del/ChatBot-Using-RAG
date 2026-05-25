"""
KSE Insights — RAG Chatbot
A Retrieval-Augmented Generation chatbot powered by Google Gemini, Qdrant, and LangChain.
"""

import os
import glob
import time
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KSE Insights — RAG Chatbot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ─── Google Font ─── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

/* ─── Hide default Streamlit branding ─── */
#MainMenu, footer, header { visibility: hidden; }

/* ─── Main background ─── */
.stApp {
    background: linear-gradient(160deg, #0F0F1A 0%, #161630 40%, #1A1A2E 100%);
}

/* ─── Sidebar glass effect ─── */
section[data-testid="stSidebar"] {
    background: rgba(26, 26, 46, 0.85) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(124, 58, 237, 0.15);
}

section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    background: linear-gradient(135deg, #7C3AED, #A78BFA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ─── Chat messages ─── */
.stChatMessage {
    background: rgba(26, 26, 46, 0.6) !important;
    backdrop-filter: blur(12px);
    border: 1px solid rgba(124, 58, 237, 0.12);
    border-radius: 16px !important;
    padding: 1rem 1.25rem !important;
    margin-bottom: 0.75rem !important;
    animation: fadeSlideIn 0.4s ease-out;
}

@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ─── Chat input ─── */
.stChatInput > div {
    background: rgba(26, 26, 46, 0.7) !important;
    border: 1px solid rgba(124, 58, 237, 0.25) !important;
    border-radius: 14px !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}

.stChatInput > div:focus-within {
    border-color: #7C3AED !important;
    box-shadow: 0 0 20px rgba(124, 58, 237, 0.15) !important;
}

.stChatInput textarea {
    color: #E2E8F0 !important;
}

/* ─── Buttons ─── */
.stButton > button {
    background: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.5rem !important;
    font-weight: 600 !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(124, 58, 237, 0.35) !important;
}

/* ─── File uploader ─── */
.stFileUploader > div {
    border: 2px dashed rgba(124, 58, 237, 0.3) !important;
    border-radius: 12px !important;
    background: rgba(124, 58, 237, 0.04) !important;
    transition: border-color 0.3s ease;
}

.stFileUploader > div:hover {
    border-color: rgba(124, 58, 237, 0.6) !important;
}

/* ─── Expander (sources) ─── */
.streamlit-expanderHeader {
    background: rgba(124, 58, 237, 0.08) !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    color: #A78BFA !important;
}

/* ─── Status / success / info boxes ─── */
.stAlert {
    border-radius: 12px !important;
    border: 1px solid rgba(124, 58, 237, 0.15) !important;
}

/* ─── Spinner ─── */
.stSpinner > div > div {
    border-top-color: #7C3AED !important;
}

/* ─── Metrics ─── */
[data-testid="stMetricValue"] {
    color: #A78BFA !important;
    font-weight: 700 !important;
}

/* ─── Hero title ─── */
.hero-title {
    text-align: center;
    padding: 2rem 0 0.5rem 0;
}

.hero-title h1 {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #7C3AED, #A78BFA, #C4B5FD);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}

.hero-title p {
    color: #94A3B8;
    font-size: 1rem;
    font-weight: 400;
}

/* ─── Status badge ─── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 500;
}

.status-ready {
    background: rgba(34, 197, 94, 0.12);
    color: #4ADE80;
    border: 1px solid rgba(34, 197, 94, 0.25);
}

.status-empty {
    background: rgba(250, 204, 21, 0.12);
    color: #FACC15;
    border: 1px solid rgba(250, 204, 21, 0.25);
}

/* ─── Divider ─── */
.custom-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(124, 58, 237, 0.3), transparent);
    margin: 1.5rem 0;
}

/* ─── Scrollbar ─── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0F0F1A; }
::-webkit-scrollbar-thumb { background: #7C3AED; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #6D28D9; }
</style>
""", unsafe_allow_html=True)


# ── Helper Functions ─────────────────────────────────────────────────────────

def get_api_key() -> str:
    """Retrieve Google API key from Streamlit secrets or environment."""
    if "GOOGLE_API_KEY" in st.secrets:
        return st.secrets["GOOGLE_API_KEY"]
    return os.environ.get("GOOGLE_API_KEY", "")


def load_and_chunk_pdf(pdf_path: str) -> list:
    """Load a PDF and split it into chunks."""
    docs = PyMuPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)


def build_vector_store(chunks: list):
    """Create an in-memory Qdrant vector store from document chunks."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = QdrantVectorStore.from_documents(
        chunks,
        embeddings,
        location=":memory:",
        collection_name="rag_docs",
    )
    return vector_store


def ask(question: str, retriever, llm) -> tuple[str, list]:
    """Run RAG: retrieve context and generate an answer. Returns (answer, source_docs)."""
    context_docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(doc.page_content for doc in context_docs)

    system_prompt = f"""You are a helpful assistant. Answer the question based ONLY on the
provided context. If the context doesn't contain the answer, say so honestly.
Be thorough, clear, and well-structured in your responses.

Context:
{context}"""

    messages = [
        ("system", system_prompt),
        ("human", question),
    ]
    response = llm.invoke(messages)
    return response.content, context_docs


# ── Session State Initialization ─────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "total_pages" not in st.session_state:
    st.session_state.total_pages = 0

if "pdf_names" not in st.session_state:
    st.session_state.pdf_names = []

if "initialized" not in st.session_state:
    st.session_state.initialized = False


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📊 KSE Insights")
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── API Key
    api_key = get_api_key()
    if not api_key:
        st.markdown("### 🔑 API Key")
        api_key = st.text_input(
            "Google API Key",
            type="password",
            placeholder="Paste your Gemini API key…",
            help="Get a free key at https://aistudio.google.com/",
        )
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
            st.rerun()
    else:
        os.environ["GOOGLE_API_KEY"] = api_key
        st.markdown(
            '<span class="status-badge status-ready">🟢 API Key Active</span>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── PDF Upload
    st.markdown("### 📄 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files to chat with",
    )

    # Process button
    bundled_pdfs = glob.glob(os.path.join(os.path.dirname(__file__), "*.pdf"))
    has_documents = bool(uploaded_files) or bool(bundled_pdfs)

    if has_documents and api_key:
        if st.button("🚀 Process Documents", use_container_width=True):
            with st.spinner("Indexing documents…"):
                all_chunks = []
                total_pages = 0
                pdf_names = []

                # Bundled PDFs
                for pdf_path in bundled_pdfs:
                    chunks = load_and_chunk_pdf(pdf_path)
                    all_chunks.extend(chunks)
                    total_pages += len(PyMuPDFLoader(pdf_path).load())
                    pdf_names.append(os.path.basename(pdf_path))

                # Uploaded PDFs
                if uploaded_files:
                    temp_dir = os.path.join(os.path.dirname(__file__), "_temp_uploads")
                    os.makedirs(temp_dir, exist_ok=True)
                    for uploaded_file in uploaded_files:
                        temp_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        chunks = load_and_chunk_pdf(temp_path)
                        all_chunks.extend(chunks)
                        total_pages += len(PyMuPDFLoader(temp_path).load())
                        pdf_names.append(uploaded_file.name)

                if all_chunks:
                    st.session_state.vector_store = build_vector_store(all_chunks)
                    st.session_state.total_chunks = len(all_chunks)
                    st.session_state.total_pages = total_pages
                    st.session_state.pdf_names = pdf_names
                    st.session_state.initialized = True
                    st.rerun()

    elif not api_key:
        st.info("Enter your API key above first.")

    elif not has_documents:
        st.warning("No PDFs found. Upload a document to get started.")

    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

    # ── Stats
    if st.session_state.initialized:
        st.markdown("### 📈 Index Stats")
        c1, c2 = st.columns(2)
        c1.metric("Pages", st.session_state.total_pages)
        c2.metric("Chunks", st.session_state.total_chunks)

        st.markdown("**Loaded PDFs:**")
        for name in st.session_state.pdf_names:
            st.markdown(f"- `{name}`")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # ── Footer
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        "<div style='text-align:center; color:#64748B; font-size:0.75rem;'>"
        "Powered by Gemini · LangChain · Qdrant"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Main Content ─────────────────────────────────────────────────────────────

# Hero
st.markdown(
    '<div class="hero-title">'
    "<h1>📊 KSE Insights</h1>"
    "<p>Ask anything about your KSE documents — powered by RAG</p>"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ── Guard: not ready yet
if not st.session_state.initialized:
    st.markdown(
        "<div style='text-align:center; padding:4rem 2rem;'>"
        "<p style='font-size:3rem; margin-bottom:1rem;'>📄</p>"
        "<h3 style='color:#A78BFA; margin-bottom:0.5rem;'>Welcome!</h3>"
        "<p style='color:#94A3B8; max-width:420px; margin:auto;'>"
        "Upload a PDF and press <b>Process Documents</b> in the sidebar to get started. "
        "Your bundled KSE brochure will be loaded automatically."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()


# ── Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📚 View Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    source_name = src.metadata.get("source", "Unknown")
                    page = src.metadata.get("page", "?")
                    st.markdown(f"**Source {i}** — `{os.path.basename(source_name)}` page {page}")
                    st.caption(src.page_content[:300] + ("…" if len(src.page_content) > 300 else ""))
                    if i < len(msg["sources"]):
                        st.markdown("---")


# ── Chat input
if prompt := st.chat_input("Ask a question about your documents…"):
    # User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    # Assistant response
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking…"):
            retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 4})
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
            answer, sources = ask(prompt, retriever, llm)

        st.markdown(answer)

        if sources:
            with st.expander("📚 View Sources"):
                for i, src in enumerate(sources, 1):
                    source_name = src.metadata.get("source", "Unknown")
                    page = src.metadata.get("page", "?")
                    st.markdown(f"**Source {i}** — `{os.path.basename(source_name)}` page {page}")
                    st.caption(src.page_content[:300] + ("…" if len(src.page_content) > 300 else ""))
                    if i < len(sources):
                        st.markdown("---")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
