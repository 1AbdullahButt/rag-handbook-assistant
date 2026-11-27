"""
app.py - Streamlit interface for the Company Handbook RAG assistant.
Run it with:  streamlit run app.py
"""
import os
import sys
import tempfile

# ChromaDB needs a newer SQLite than Streamlit Cloud has. If pysqlite3 is installed
# (it is on Streamlit Cloud, see requirements.txt) we use it instead.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import pandas as pd
import streamlit as st

import rag

SAMPLE_FOLDER = os.path.join(rag.BASE_DIR, "sample_docs")
DEFAULT_MODEL = "openai/gpt-oss-120b"

st.set_page_config(page_title="Company Handbook Assistant", page_icon="📚", layout="wide")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def get_secret(name, default=None):
    """Read a key from Streamlit secrets, then from environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass            # no secrets file (for example when running locally)
    return os.environ.get(name, default)


@st.cache_resource
def open_collection():
    return rag.get_collection()


def ingest_uploaded_files(collection, uploaded_files):
    """Save each uploaded file to a temp folder (keeping its name) and ingest it."""
    messages = []
    with tempfile.TemporaryDirectory() as folder:
        for uploaded in uploaded_files:
            path = os.path.join(folder, uploaded.name)
            with open(path, "wb") as f:
                f.write(uploaded.getbuffer())
            try:
                messages.append(rag.ingest_file(collection, path))
            except Exception as error:
                messages.append(f"❌ {uploaded.name}: {error}")
    return messages


def ingest_sample_documents(collection):
    messages = []
    for name in sorted(os.listdir(SAMPLE_FOLDER)):
        try:
            messages.append(rag.ingest_file(collection, os.path.join(SAMPLE_FOLDER, name)))
        except Exception as error:
            messages.append(f"❌ {name}: {error}")
    return messages


collection = open_collection()
api_key = get_secret("GROQ_API_KEY")
model = get_secret("GROQ_MODEL", DEFAULT_MODEL)

# Session memory (kept while the page is open)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("last_chunks", [])
st.session_state.setdefault("ingest_messages", [])
st.session_state.setdefault("sample_checked", False)

# First visit with an empty knowledge base: load the sample documents so the demo works
if collection.count() == 0 and not st.session_state["sample_checked"]:
    with st.spinner("Loading the sample documents (the first time takes a minute)..."):
        st.session_state["ingest_messages"] = ingest_sample_documents(collection)
st.session_state["sample_checked"] = True


# ----------------------------------------------------------------------
# Sidebar: settings
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, rag.DEFAULT_TOP_K)
    min_similarity = st.slider(
        "Minimum similarity", 0.0, 1.0, rag.DEFAULT_MIN_SIMILARITY, 0.01,
        help="Chunks less similar than this are ignored. If none are similar enough, "
             "the assistant says it couldn't find the answer.",
    )
    if api_key:
        st.success("API key found")
    else:
        st.warning("No GROQ_API_KEY found. Retrieval works, but answers cannot be written.")

    st.divider()
    if st.button("📚 Load sample documents"):
        st.session_state["ingest_messages"] = ingest_sample_documents(collection)
    if st.button("🗑️ Clear knowledge base"):
        rag.clear_knowledge_base(collection)
        st.session_state["ingest_messages"] = ["Knowledge base cleared."]
        st.session_state["last_chunks"] = []
    if st.button("🔄 New conversation"):
        st.session_state["messages"] = []
        st.session_state["last_chunks"] = []


# ----------------------------------------------------------------------
# Title
# ----------------------------------------------------------------------
st.title("📚 Company Handbook Assistant")
st.caption("Ask questions about the Brightwave Technologies documents (a made-up company). "
           "Answers come only from the documents in the knowledge base.")

# ----------------------------------------------------------------------
# Section 1: upload + knowledge base table
# ----------------------------------------------------------------------
st.subheader("1. Documents")
left, right = st.columns([1, 1])

with left:
    uploaded_files = st.file_uploader(
        "Upload files (PDF, DOCX, TXT, MD or CSV)",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
    )
    if st.button("⚡ Ingest", type="primary", disabled=not uploaded_files):
        with st.spinner("Reading, chunking and embedding..."):
            st.session_state["ingest_messages"] = ingest_uploaded_files(collection, uploaded_files)
    for message in st.session_state["ingest_messages"]:
        st.write(message)

with right:
    st.markdown("**Knowledge base**")
    table = rag.knowledge_base_table(collection)
    if table:
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
        st.caption(f"{collection.count()} chunks in total")
    else:
        st.info("The knowledge base is empty. Upload files and click Ingest.")

# ----------------------------------------------------------------------
# Section 2: chat + retrieved chunks
# ----------------------------------------------------------------------
st.subheader("2. Ask a question")
chat_column, chunks_column = st.columns([3, 2])

with chat_column:
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    question = st.chat_input("Ask something, for example: How many days of annual leave do I get?")

if question:
    banned_words = rag.load_banned_words()
    with st.spinner("Searching the documents..."):
        answer, chunks = rag.answer_question(
            collection, question, api_key, model, banned_words, top_k, min_similarity
        )
    st.session_state["messages"] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    st.session_state["last_chunks"] = chunks
    st.rerun()

with chunks_column:
    st.markdown("**🔎 Retrieved chunks** (for the last question)")
    if st.session_state["last_chunks"]:
        for number, chunk in enumerate(st.session_state["last_chunks"], start=1):
            with st.container(border=True):
                st.markdown(f"**[{number}] {chunk['source']}** · {chunk['location']}")
                st.caption(f"Similarity: {chunk['similarity']}")
                st.write(chunk["text"])
    else:
        st.caption("Nothing retrieved yet. Ask a question to see which chunks were used.")
