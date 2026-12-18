import os
import re
from pathlib import Path
from typing import List

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Model Tenancy Act Rental Rights Advisor",
    page_icon="🏠",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Place the extracted Qdrant folder beside app.py.
QDRANT_PATH = BASE_DIR / "tenancy_qdrant"
COLLECTION_NAME = "tenancy_act_hybrid"

st.markdown(
    """
    <style>
    /* Overall page */
    .stApp {
        background: linear-gradient(135deg, #f7fafc 0%, #eef6f5 55%, #f5f7fb 100%);
        color: #1e293b;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1180px;
        padding-top: 1.8rem;
        padding-bottom: 5rem;
    }
    /* Hero */
    .hero {
        padding: 28px 30px 24px;
        border-radius: 24px;
        background: linear-gradient(120deg, #0f766e 0%, #155e75 52%, #243b70 100%);
        color: white;
        box-shadow: 0 12px 32px rgba(15, 70, 90, .14);
        margin-bottom: 22px;
    }
    .hero-kicker {
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: 12px;
        font-weight: 750;
        color: #b9eee5;
        margin-bottom: 8px;
    }
    .hero-title { font-size: 32px; font-weight: 850; line-height: 1.2; margin: 0; }
    .hero-subtitle { font-size: 15px; color: #e1f4f4; margin-top: 10px; max-width: 760px; }
    .hero-pills { display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }
    .hero-pill {
        border:1px solid rgba(255,255,255,.3); background:rgba(255,255,255,.12);
        padding:6px 11px; border-radius:999px; font-size:12px; color:#f2ffff;
    }
    .section-heading { font-size:21px; font-weight:800; color:#183b4b; margin: 8px 0 4px; }
    .section-subheading { color:#64748b; font-size:14px; margin-bottom:15px; }
    /* Suggested prompt buttons */
    .stButton > button {
        border: 1px solid #d5e7e5;
        border-radius: 15px;
        background: rgba(255,255,255,.92);
        color: #254957;
        min-height: 68px;
        text-align: left;
        padding: 12px 16px;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(31, 70, 80, .04);
        transition: all .18s ease;
    }
    .stButton > button:hover {
        border-color: #29988d;
        background: #f0fbf9;
        color: #0f766e;
        transform: translateY(-2px);
    }
    /* Chat bubbles */
    [data-testid="stChatMessage"] {
        border-radius: 18px;
        padding: 16px 19px;
        margin: 12px 0;
        border: 1px solid #e0e9ed;
        box-shadow: 0 5px 18px rgba(31, 70, 80, .045);
        background: rgba(255,255,255,.94);
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #fff9ed;
        border-left: 5px solid #e8a22a;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background: #effaf8;
        border-left: 5px solid #16877c;
    }
    [data-testid="stChatInput"] {
        border: 1px solid #b7d8d4;
        border-radius: 18px;
        box-shadow: 0 7px 24px rgba(20, 95, 95, .10);
    }
    [data-testid="stChatInput"] textarea { padding: 14px; }
    [data-testid="stExpander"] {
        border: 1px solid #d9e8e6;
        border-radius: 14px;
        background: rgba(255,255,255,.8);
    }
    div[data-testid="stAlert"] { border-radius: 14px; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Your rental rights, explained simply</div>
      <div class="hero-title">🏠 Housing & Rental Rights Advisor</div>
      <div class="hero-subtitle">
        Ask questions about the Model Tenancy Act, 2021. Get clear, grounded answers
        supported by relevant passages from the Act.
      </div>
      <div class="hero-pills">
        <span class="hero-pill">📘 Model Tenancy Act, 2021</span>
        <span class="hero-pill">🔎 Hybrid document search</span>
        <span class="hero-pill">🤖 AI-powered legal information</span>
        <span class="hero-pill">📄 Source passages included</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-heading">How can I help you today?</div>'
    '<div class="section-subheading">Choose a suggested question or type your own below.</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------
# 2. SIDEBAR OPTIONS
# --------------------------------------------------
with st.sidebar:
    st.header("⚙️ Assistant Settings")
    try:
        gemini_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        gemini_key = os.getenv("GEMINI_API_KEY", "")
    if not gemini_key:
        gemini_key = st.text_input("Gemini API key", type="password")
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
        os.environ["GOOGLE_API_KEY"] = gemini_key

    rewrite_enabled = st.checkbox("Enable query rewriting", value=True)
    fetch_k = st.slider("Hybrid retrieval candidates", 5, 30, 15)
    rerank_n = st.slider("Cross-encoder rerank top-N", 3, 15, 8)
    final_k = st.slider("Final context chunks (MMR)", 2, 8, 5)
    lambda_mult = st.slider("MMR relevance/diversity", 0.1, 1.0, 0.6, 0.05)
    show_sources = st.checkbox("Show retrieved source passages", value=True)

if not gemini_key:
    st.warning("Add GEMINI_API_KEY to your .env file or enter it in the sidebar.")
    st.stop()

# --------------------------------------------------
# 3. LOAD LOCAL QDRANT + EMBEDDING + RERANKER
# --------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model, Qdrant index and reranker...")
def load_retrieval():
    if not QDRANT_PATH.exists():
        raise FileNotFoundError(
            f"Qdrant folder not found: {QDRANT_PATH}. "
            "Extract your downloaded Qdrant database folder beside app.py."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    client = QdrantClient(path=str(QDRANT_PATH), read_only=True)
    available = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in available:
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' not found. Collections in DB: {available}. "
            "Check the collection name used in your Colab notebook."
        )

    store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )
    return store, client, embeddings, reranker


try:
    vector_store, qdrant_client, embeddings, reranker = load_retrieval()
    st.sidebar.success("Local Qdrant hybrid database loaded")
except Exception as exc:
    st.error(f"Could not load the retrieval database: {exc}")
    st.stop()

# --------------------------------------------------
# 4. GEMINI MODEL AND QUERY REWRITER
# --------------------------------------------------
@st.cache_resource
def load_llm():
    model = init_chat_model(
        "google_genai:gemini-3.5-flash-lite",
        temperature=0,
    )
    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a search-query optimizer for the Model Tenancy Act, 2021. "
            "Rewrite the user's question as a concise, standalone search query. "
            "Preserve legal terms, topics, and section numbers. Output only the query.",
        ),
        ("human", "{question}"),
    ])
    rewrite_chain = rewrite_prompt | model | StrOutputParser()
    return model, rewrite_chain


try:
    llm, rewrite_chain = load_llm()
except Exception as exc:
    st.error(f"Gemini initialization failed: {exc}")
    st.stop()

# --------------------------------------------------
# 5. RETRIEVAL PIPELINE: REWRITE -> HYBRID -> RERANK -> MMR
# --------------------------------------------------
def rewrite_query(question: str) -> str:
    if not rewrite_enabled:
        return question
    try:
        result = rewrite_chain.invoke({"question": question}).strip()
        return result or question
    except Exception:
        return question


def rerank_docs(query: str, docs: List[Document], top_n: int) -> List[Document]:
    if not docs:
        return []
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in ranked[:top_n]]


def apply_mmr(query: str, docs: List[Document], k: int, diversity: float) -> List[Document]:
    if not docs or len(docs) <= k:
        return docs

    q_vec = np.asarray(embeddings.embed_query(query), dtype=np.float32)
    d_vecs = np.asarray(
        embeddings.embed_documents([doc.page_content for doc in docs]),
        dtype=np.float32,
    )
    similarity = d_vecs @ q_vec
    selected = [int(np.argmax(similarity))]
    candidates = [i for i in range(len(docs)) if i != selected[0]]

    while len(selected) < k and candidates:
        best_idx, best_score = None, -float("inf")
        for idx in candidates:
            redundancy = max(float(d_vecs[idx] @ d_vecs[j]) for j in selected)
            score = diversity * float(similarity[idx]) - (1 - diversity) * redundancy
            if score > best_score:
                best_idx, best_score = idx, score
        selected.append(best_idx)
        candidates.remove(best_idx)

    return [docs[i] for i in selected]


def retrieve(question: str):
    search_query = rewrite_query(question)
    candidates = vector_store.similarity_search(search_query, k=fetch_k)
    reranked = rerank_docs(search_query, candidates, min(rerank_n, len(candidates)))
    final_docs = apply_mmr(
        search_query, reranked, min(final_k, len(reranked)), lambda_mult
    )
    trace = {
        "rewritten_query": search_query,
        "retrieved": len(candidates),
        "reranked": len(reranked),
        "final_chunks": len(final_docs),
    }
    return final_docs, trace


def format_context(docs: List[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        source = metadata.get("source_file") or metadata.get("source") or metadata.get("file_name") or "Source document"
        page = metadata.get("page") or metadata.get("page_number")
        label = f"[Passage {i} | Source: {source}"
        if page is not None:
            label += f" | Page: {page}"
        label += "]"
        parts.append(f"{label}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a legal information assistant specializing in
the Model Tenancy Act, 2021.

Answer the user's question using ONLY the retrieved
passages from the Model Tenancy Act.

IMPORTANT RULES:
- Never invent legal provisions or section numbers.
- Do not answer using information outside the retrieved context.
- If the retrieved passages do not contain the answer,
  clearly state that the information was not found.
- Explain legal provisions in simple language.
- Use clear headings and bullet points.
- Highlight important terms using bold text.
- Add chapter or section citations wherever supported
  by the retrieved passages.

RESPONSE FORMAT:

Start with a short introductory sentence.

Use a heading such as:
**Relevant Rules**

Explain the rules using bullet points.

Example:
- **Security Deposit:** The security deposit for
  residential premises shall not exceed two months' rent
  [Model Tenancy Act, 2021, Chapter III].

- **Refund:** The security deposit shall be refunded
  after taking over vacant possession, after making
  deductions for any tenant liability
  [Model Tenancy Act, 2021, Chapter III].

Only use these example citations if supported by
the actual retrieved passages. Never guess.

Then include:

**Sources Cited**
- Model Tenancy Act, 2021, Chapter III
- Model Tenancy Act, 2021, Section XX

List ONLY the sources actually supported by context.

Finally include this disclaimer:

*The Model Tenancy Act is a model law, and its
applicability depends on adoption and applicable law
in the relevant State or Union Territory. This
information is not legal advice.*

Keep answers structured, clear and detailed.
"""
    ),
    (
        "human",
        """
Retrieved Model Tenancy Act passages:

{context}

User Question:
{question}

Prepare the answer using the required response format.
"""
    )
])

answer_chain = answer_prompt | llm | StrOutputParser()

# --------------------------------------------------
# 6. CHAT UI
# --------------------------------------------------
st.markdown("### 💬 Explore rental rights")
examples = [
    "What is the maximum security deposit for a residential tenancy?",
    "Who is responsible for repairs in a rented property?",
    "How can rent be revised during a tenancy?",
    "What is the role of the Rent Authority?",
]
example_cols = st.columns(2)
for i, sample in enumerate(examples):
    with example_cols[i % 2]:
        if st.button(sample, key=f"example_{i}", use_container_width=True):
            st.session_state["selected_question"] = sample

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🧑‍💼" if message["role"] == "user" else "🏠"):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about tenancy or rental rights...")
if st.session_state.get("selected_question"):
    question = st.session_state.pop("selected_question")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🏠"):
        try:
            with st.spinner("Searching the Act, reranking passages and preparing an answer..."):
                documents, trace = retrieve(question)
                if not documents:
                    answer = "I couldn't find relevant information in the indexed Model Tenancy Act material."
                else:
                    answer = answer_chain.invoke({
                        "context": format_context(documents),
                        "question": question,
                    })
            st.markdown(answer)

            if show_sources and documents:
                st.markdown("### Sources Cited")

                sources = []
                for doc in documents:
                    metadata = doc.metadata or {}
                    source = (
                        metadata.get("source_file")
                        or metadata.get("source")
                        or metadata.get("file_name")
                        or "Tenancy.pdf"
                    )
                    if source not in sources:
                        sources.append(source)

                for source in sources:
                    st.markdown(f"- {source}")

                with st.expander("🛠️ Advanced RAG Pipeline Trace"):
                    st.markdown(
                        f"**Rewritten Query:** {trace['rewritten_query']}"
                    )
                    st.markdown(
                        "**Metadata Filter:** None (All Documents)"
                    )
                    st.markdown(
                        f"**Stage Flow:** Hybrid {trace['retrieved']} "
                        f"→ Reranker {trace['reranked']} "
                        f"→ MMR {trace['final_chunks']} final chunks"
                    )

                with st.expander(
                    f"🔍 View Final Tenancy Chunks ({len(documents)} passages)"
                ):
                    for idx, doc in enumerate(documents, start=1):
                        metadata = doc.metadata or {}
                        source = (
                            metadata.get("source_file")
                            or metadata.get("source")
                            or metadata.get("file_name")
                            or "Tenancy.pdf"
                        )
                        page = metadata.get("page") or metadata.get("page_number")

                        st.markdown(
                            f"**[{idx}] Model Tenancy Act, 2021**"
                        )
                        st.caption(
                            f"Source File: {source}"
                            + (f" | Page: {page}" if page else "")
                        )
                        st.write(doc.page_content)
                        st.divider()

        except Exception as exc:
            answer = "An error occurred while answering your question."
            st.error(f"Details: {exc}")

    st.session_state.messages.append({"role": "assistant", "content": answer})

st.divider()
st.caption(
    "Model Tenancy Act, 2021 | Hybrid RAG with Qdrant, MiniLM embeddings, "
    "BM25 sparse retrieval, Cross-Encoder reranking, MMR and Gemini"
)
