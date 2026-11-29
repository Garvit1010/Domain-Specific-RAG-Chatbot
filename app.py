import os
import streamlit as st
from rag_pipeline import DomainRAGPipeline

st.set_page_config(page_title="Domain-Specific RAG Chatbot", page_icon="📚", layout="wide")

st.title("📚 Domain-Specific RAG Chatbot for PDF Question Answering")
st.caption("Upload course notes, company policies, manuals, or handbooks and ask grounded questions with exact page citations.")

with st.expander("🛡️ Responsible AI, Security & Guardrail Notice", expanded=False):
    st.markdown("""
    - **Strict Context Grounding:** Answers are generated strictly from retrieved PDF chunks. If information is missing, the bot refuses rather than inventing facts.
    - **Prompt Injection Defense:** Instructions embedded inside uploaded documents are ignored.
    - **API Key & Data Safety:** API keys remain in session memory or `.env` (never stored in code/GitHub). Always verify high-stakes legal or policy decisions against the cited source page.
    """)

if "pipeline" not in st.session_state:
    st.session_state.pipeline = DomainRAGPipeline(chunk_size=800, chunk_overlap=120)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_stats" not in st.session_state:
    st.session_state.index_stats = None

with st.sidebar:
    st.header("📂 Document Ingestion")
    uploaded_pdfs = st.file_uploader(
        "Upload PDF Documents (Max 10 MB each)",
        type=["pdf"],
        accept_multiple_files=True
    )

    col_p1, col_p2 = st.columns(2)
    process_btn = col_p1.button("⚙️ Process Documents", use_container_width=True)
    clear_docs_btn = col_p2.button("🗑️ Clear Docs", use_container_width=True)

    if clear_docs_btn:
        st.session_state.pipeline = DomainRAGPipeline(chunk_size=800, chunk_overlap=120)
        st.session_state.index_stats = None
        st.session_state.messages = []
        st.success("Documents and index cleared.")

    if process_btn:
        if not uploaded_pdfs:
            st.warning("Please upload at least one PDF file first.")
        else:
            with st.spinner("Extracting text, chunking, and building FAISS index..."):
                try:
                    file_tuples = [(f.name, f.read()) for f in uploaded_pdfs]
                    stats = st.session_state.pipeline.ingest_pdfs(file_tuples)
                    st.session_state.index_stats = stats
                    st.success(f"Indexed {stats['files_count']} PDF(s) ({stats['pages_count']} pages → {stats['chunks_count']} chunks).")
                except Exception as e:
                    st.error(f"Processing failed: {e}")

    if st.button("📥 Load Built-In Sample PDFs", use_container_width=True):
        sample_dir = "documents"
        if os.path.exists(sample_dir):
            sample_files = [
                (fn, open(os.path.join(sample_dir, fn), "rb").read())
                for fn in sorted(os.listdir(sample_dir)) if fn.endswith(".pdf")
            ]
            if sample_files:
                with st.spinner("Indexing built-in sample PDFs..."):
                    stats = st.session_state.pipeline.ingest_pdfs(sample_files)
                    st.session_state.index_stats = stats
                    st.success(f"Loaded {stats['files_count']} sample PDFs ({stats['chunks_count']} chunks).")

    if st.session_state.index_stats:
        st.info(
            f"**Indexed Files:** {', '.join(st.session_state.pipeline.indexed_files)}\n\n"
            f"**Chunks:** {st.session_state.index_stats['chunks_count']} | "
            f"**Embeddings:** `{st.session_state.index_stats['embedding_backend']}`"
        )

    st.divider()
    st.header("🤖 LLM Settings (Optional)")
    provider = st.selectbox("Provider", ["Auto", "Groq", "Gemini", "OpenAI", "Built-in Grounded Mode"])
    api_key = st.text_input("API Key (optional — works without key)", type="password")
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=2, max_value=5, value=3)

    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📌 Retrieved Sources & Similarity Scores"):
                for idx, src in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**{idx}. {src['source']} — Page {src['page']}** (Similarity: `{src['score']}`)\n"
                        f"> {src['text']}"
                    )

user_query = st.chat_input("Ask a question about your uploaded PDFs...")

if user_query:
    if not st.session_state.index_stats:
        st.warning("Please upload and click **Process Documents** (or **Load Built-In Sample PDFs**) in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching FAISS vector store and verifying context..."):
                selected_provider = "None" if provider == "Built-in Grounded Mode" else provider
                result = st.session_state.pipeline.ask(
                    user_query,
                    top_k=top_k,
                    provider=selected_provider,
                    api_key=api_key
                )
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("📌 Retrieved Sources & Similarity Scores"):
                        for idx, src in enumerate(result["sources"], start=1):
                            st.markdown(
                                f"**{idx}. {src['source']} — Page {src['page']}** (Similarity: `{src['score']}`)\n"
                                f"> {src['text']}"
                            )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })
