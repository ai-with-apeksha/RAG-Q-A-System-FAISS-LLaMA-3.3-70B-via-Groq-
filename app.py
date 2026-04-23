import streamlit as st
from groq import Groq
import fitz                        # PyMuPDF  – PDF parsing
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A · Groq",
    page_icon="📄",
    layout="centered",
)

st.title("📄 RAG Document Q&A")
st.caption("Upload a PDF → ask questions → answers powered by **Groq (Free)** + FAISS")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "Groq API Key (Free)",
        type="password",
        placeholder="gsk_...",
        help="Get your FREE key at https://console.groq.com",
    )
    st.markdown("🔗 [Get free Groq API key](https://console.groq.com)")

    groq_model = st.selectbox(
        "Model",
        [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        index=0,
        help="All models are free on Groq",
    )

    st.markdown("---")
    st.markdown("**RAG Pipeline**")
    st.markdown("""
1. 📥 Load PDF
2. ✂️ Chunk text
3. 🔢 Embed (local model)
4. 🗄️ Store in FAISS
5. 🔍 Retrieve top-K chunks
6. 🤖 Generate answer (Groq)
    """)

    st.markdown("---")
    chunk_size    = st.slider("Chunk size (words)",    100, 600, 300, 50)
    chunk_overlap = st.slider("Chunk overlap (words)",   0, 150,  50, 10)
    top_k         = st.slider("Top-K chunks",            1,   8,   4)


# ── Cached embedding model ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading local embedding model (one-time)…")
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ── Step 1 · Extract text ─────────────────────────────────────────────────────
def extract_text(uploaded_file):
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = [page.get_text() for page in doc]
    n = len(doc)
    doc.close()
    return pages, n


# ── Step 2 · Chunk ────────────────────────────────────────────────────────────
def chunk_pages(pages: List[str], size: int, overlap: int) -> List[str]:
    full_text = " ".join(pages)
    words = full_text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + size])
        if chunk.strip():
            chunks.append(chunk)
        i += size - overlap
    return chunks


# ── Steps 3 & 4 · Embed + FAISS index ────────────────────────────────────────
def build_index(chunks: List[str], embedder):
    with st.spinner("Creating embeddings & building FAISS index…"):
        vecs = embedder.encode(chunks, show_progress_bar=False)
        vecs = np.array(vecs, dtype="float32")
        faiss.normalize_L2(vecs)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
    return index


# ── Step 5 · Retrieve ─────────────────────────────────────────────────────────
def retrieve(query: str, index, chunks: List[str], embedder, k: int) -> List[dict]:
    q = embedder.encode([query], show_progress_bar=False)
    q = np.array(q, dtype="float32")
    faiss.normalize_L2(q)
    scores, idxs = index.search(q, k)
    return [
        {"chunk": chunks[idx], "score": float(score), "idx": int(idx)}
        for score, idx in zip(scores[0], idxs[0])
        if idx != -1
    ]


# ── Step 6 · Generate answer via Groq (Free) ─────────────────────────────────
def generate_answer(question: str, context_chunks: List[dict], api_key: str, model: str) -> str:
    client = Groq(api_key=api_key)
    context = "\n\n".join(
        f"[Excerpt {i+1}]:\n{c['chunk']}"
        for i, c in enumerate(context_chunks)
    )
    system_prompt = (
        "You are a helpful assistant. Answer questions using ONLY the document excerpts provided. "
        "If the answer is not in the excerpts, say: \"I could not find that information in the document.\""
    )
    user_prompt = f"Document excerpts:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=1024,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


# ── Session state ─────────────────────────────────────────────────────────────
for key in ("faiss_index", "chunks", "chat_history", "doc_stats"):
    if key not in st.session_state:
        st.session_state[key] = None
if st.session_state.chat_history is None:
    st.session_state.chat_history = []


# ── UI: Upload ────────────────────────────────────────────────────────────────
st.subheader("Step 1 · Upload PDF")
uploaded = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded:
    if (
        st.session_state.doc_stats is None
        or st.session_state.doc_stats.get("name") != uploaded.name
    ):
        embedder = load_embedder()

        with st.spinner("Reading PDF…"):
            pages, num_pages = extract_text(uploaded)

        with st.spinner("Chunking text…"):
            chunks = chunk_pages(pages, chunk_size, chunk_overlap)

        faiss_index = build_index(chunks, embedder)

        st.session_state.faiss_index  = faiss_index
        st.session_state.chunks       = chunks
        st.session_state.chat_history = []
        st.session_state.doc_stats    = {
            "name":   uploaded.name,
            "pages":  num_pages,
            "chunks": len(chunks),
            "words":  sum(len(c.split()) for c in chunks),
        }

    stats = st.session_state.doc_stats
    col1, col2, col3 = st.columns(3)
    col1.metric("Pages",  stats["pages"])
    col2.metric("Chunks", stats["chunks"])
    col3.metric("Words",  f"{stats['words']:,}")
    st.success(f"✅ **{stats['name']}** indexed and ready!")


# ── UI: Q&A ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("Step 2 · Ask questions")

ready = st.session_state.faiss_index is not None

if not ready:
    st.info("Upload a PDF above to enable Q&A.")
elif not api_key:
    st.warning("⬅️ Enter your free Groq API key in the sidebar to start.")
else:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander(f"📎 {len(msg['sources'])} source chunks used"):
                    for src in msg["sources"]:
                        st.markdown(f"**Chunk {src['idx']+1}** · similarity `{src['score']:.3f}`")
                        st.caption(src["chunk"][:300] + ("…" if len(src["chunk"]) > 300 else ""))

    question = st.chat_input("Ask something about the document…")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks…"):
                embedder = load_embedder()
                hits = retrieve(question, st.session_state.faiss_index,
                                st.session_state.chunks, embedder, top_k)

            with st.spinner(f"Asking Groq ({groq_model})…"):
                try:
                    answer = generate_answer(question, hits, api_key, groq_model)
                except Exception as e:
                    answer = f"❌ Groq API error: {e}"

            st.markdown(answer)

            if hits:
                with st.expander(f"📎 {len(hits)} source chunks used"):
                    for src in hits:
                        st.markdown(f"**Chunk {src['idx']+1}** · similarity `{src['score']:.3f}`")
                        st.caption(src["chunk"][:300] + ("…" if len(src["chunk"]) > 300 else ""))

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sources": hits}
        )