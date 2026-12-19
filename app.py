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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    .stApp {
        background: #F6F4EE;
        color: #19324B;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1320px;
        padding-top: 1.25rem;
        padding-bottom: 4rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102A43 0%, #173D55 100%);
    }
    [data-testid="stSidebar"] * { color: #F7F4EA; }
    [data-testid="stSidebar"] hr { border-color: #35556C; }

    .brand-mark {
        width: 48px; height: 48px; display:flex; align-items:center;
        justify-content:center; border-radius:15px;
        background:linear-gradient(135deg,#D8B36A,#F0D9A3);
        color:#102A43; font-size:25px; margin-bottom:12px;
    }
    .brand-title {
        font-family:'Playfair Display',serif; font-size:25px;
        font-weight:700; line-height:1.1; color:#F7F4EA;
    }
    .brand-sub { color:#B8CCD8 !important; font-size:12px; margin-top:8px; }

    .hero {
        position:relative; overflow:hidden;
        padding:36px 38px 30px; border-radius:25px;
        background:linear-gradient(115deg,#102A43 0%,#174A5B 58%,#1B756D 100%);
        color:#F7F4EA; margin-bottom:26px;
        box-shadow:0 16px 38px rgba(16,42,67,.14);
        border:1px solid rgba(255,255,255,.12);
    }
    .hero:after {
        content:""; position:absolute; width:270px;height:270px;
        border:1px solid rgba(236,220,174,.25);border-radius:50%;
        right:-70px;top:-100px;
        box-shadow:0 0 0 30px rgba(236,220,174,.04),0 0 0 65px rgba(236,220,174,.035);
    }
    .hero-kicker {
        color:#D9C18B; font-size:11px; font-weight:700;
        text-transform:uppercase; letter-spacing:2px; margin-bottom:12px;
    }
    .hero-title {
        font-family:'Playfair Display',serif; font-size:clamp(30px,4vw,43px);
        font-weight:700; line-height:1.15; max-width:720px;
    }
    .hero-subtitle { color:#DCE8E8; font-size:15px; line-height:1.7; margin-top:13px; max-width:700px; }
    .hero-pills { display:flex; flex-wrap:wrap; gap:8px; margin-top:20px; }
    .hero-pill {
        border:1px solid rgba(255,255,255,.2); background:rgba(255,255,255,.08);
        padding:7px 12px; border-radius:999px; font-size:11px; color:#F1F5F1;
    }

    .eyebrow { color:#8B9AA7; text-transform:uppercase; letter-spacing:1.5px; font-size:10px; font-weight:700; }
    .section-heading { font-family:'Playfair Display',serif; font-size:23px; font-weight:700; color:#19324B; margin:7px 0; }
    .section-subheading { color:#728194; font-size:13px; margin-bottom:17px; }
    .trust-note {
        background:#E8F1EC; border:1px solid #D1E2D8; color:#35695A;
        border-radius:12px; padding:12px 15px; font-size:12px; margin:12px 0 20px;
    }
    .topic-card {
        background:#FFFFFF; border:1px solid #E5E5DE; border-radius:16px;
        padding:17px; min-height:112px; box-shadow:0 5px 16px rgba(25,50,75,.035);
    }
    .topic-title { color:#19324B; font-weight:700; font-size:14px; }
    .topic-desc { color:#7C8996; font-size:12px; line-height:1.5; margin-top:7px; }

    .stButton > button {
        border:1px solid #E0E5E1; border-radius:14px;
        background:#FFFFFF; color:#26465A; min-height:56px;
        text-align:left; padding:11px 15px; font-weight:600;
        box-shadow:0 4px 12px rgba(25,50,75,.035); transition:all .18s ease;
    }
    .stButton > button:hover {
        border-color:#2A897D; background:#EFF7F3; color:#1B7168;
        transform:translateY(-1px);
    }
    [data-testid="stChatMessage"] {
        border-radius:18px; padding:15px 18px; margin:12px 0;
        border:1px solid #E3E8E4; box-shadow:0 5px 17px rgba(25,50,75,.035);
        background:#FFFFFF;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background:#FFF9EE; border-left:4px solid #D7A85F;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background:#F0F7F3; border-left:4px solid #258578;
    }
    [data-testid="stChatInput"] {
        border:1px solid #BFD4CB; border-radius:18px;
        box-shadow:0 7px 22px rgba(25,80,70,.08); background:#FFFFFF;
    }
    [data-testid="stExpander"] { border:1px solid #DCE5DF; border-radius:14px; background:#FFFFFF; }
    div[data-testid="stAlert"] { border-radius:13px; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Housing & Rental Rights • AI Assistant</div>
      <div class="hero-title">Understand your rental rights.<br>One question at a time.</div>
      <div class="hero-subtitle">
        Explore the Model Tenancy Act, 2021 with clear, document-based answers.
        Ask a question, read the explanation, and open the source passages to verify it.
      </div>
      <div class="hero-pills">
        <span class="hero-pill">📘 Official Act as knowledge source</span>
        <span class="hero-pill">🔎 Hybrid document retrieval</span>
        <span class="hero-pill">📄 Section-aware source passages</span>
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
    st.markdown("""
    <div style="padding:18px 4px 22px;">
      <div class="brand-mark">⌂</div>
      <div class="brand-title">Rental Rights<br>Advisor</div>
      <div class="brand-sub">Ask · Understand · Verify</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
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
st.markdown(
    '<div class="eyebrow">Start here</div>'
    '<div class="section-heading">What would you like to understand?</div>'
    '<div class="section-subheading">Choose a topic below or ask in your own words.</div>',
    unsafe_allow_html=True,
)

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

st.markdown("""
<div class="trust-note">
  <b>Source-first answers</b> &nbsp; Your response is generated from retrieved
  passages in the Model Tenancy Act. Open the source panels below the answer
  to check the supporting text.
</div>
""", unsafe_allow_html=True)

# Simple topic navigation
with st.expander("Explore common rental topics", expanded=False):
    topic_cols = st.columns(3)
    topic_prompts = [
        ("📝 Agreement", "What does the Act say about written tenancy agreements?"),
        ("💰 Rent & Deposit", "Explain rent and security deposit provisions in the Act."),
        ("🛠️ Repairs", "Who is responsible for repairs under the Act?"),
        ("📣 Termination", "Explain tenancy termination provisions in the Act."),
        ("🏛️ Rent Authority", "What is the role of the Rent Authority under the Act?"),
        ("⚖️ Disputes", "How are tenancy disputes addressed in the Act?"),
    ]
    for i, (label, prompt) in enumerate(topic_prompts):
        with topic_cols[i % 3]:
            if st.button(label, key=f"topic_prompt_{i}", use_container_width=True):
                st.session_state["selected_question"] = prompt

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display saved conversation
for message in st.session_state.messages:
    with st.chat_message(
        message["role"],
        avatar="👤" if message["role"] == "user" else "⚖️"
    ):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("documents"):
            docs = message["documents"]
            if show_sources:
                source_items = []
                for doc in docs:
                    metadata = doc.get("metadata", {})
                    source = (
                        metadata.get("source_file")
                        or metadata.get("source")
                        or metadata.get("file_name")
                        or "Model Tenancy Act, 2021"
                    )
                    page = metadata.get("page") or metadata.get("page_number")
                    label = source + (f" · Page {page}" if page else "")
                    if label not in source_items:
                        source_items.append(label)
                with st.expander("📚 Sources & passages used"):
                    st.markdown("**Source references**")
                    for item in source_items:
                        st.markdown(f"- {item}")
                    st.markdown("---")
                    for idx, doc in enumerate(docs, start=1):
                        metadata = doc.get("metadata", {})
                        source = metadata.get("source_file") or metadata.get("source") or "Model Tenancy Act, 2021"
                        page = metadata.get("page") or metadata.get("page_number")
                        st.markdown(f"**Passage {idx} · {source}" + (f" · Page {page}" if page else "") + "**")
                        st.write(doc.get("page_content", ""))
                        st.divider()
            if message.get("trace"):
                with st.expander("⚙️ Retrieval details"):
                    trace = message["trace"]
                    st.caption(f"Query rewrite: {trace.get('rewritten_query', '')}")
                    st.caption(
                        f"Hybrid retrieval: {trace.get('retrieved', 0)} candidates → "
                        f"reranker: {trace.get('reranked', 0)} → "
                        f"MMR: {trace.get('final_chunks', 0)} passages"
                    )

question = st.chat_input(
    "Ask about agreements, rent, deposits, repairs, or a section of the Act..."
)
if st.session_state.get("selected_question"):
    question = st.session_state.pop("selected_question")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="⚖️"):
        try:
            with st.spinner("Searching the Act and preparing a source-grounded answer..."):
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
                sources = []
                for doc in documents:
                    metadata = doc.metadata or {}
                    source = (
                        metadata.get("source_file")
                        or metadata.get("source")
                        or metadata.get("file_name")
                        or "Model Tenancy Act, 2021"
                    )
                    page = metadata.get("page") or metadata.get("page_number")
                    label = source + (f" · Page {page}" if page else "")
                    if label not in sources:
                        sources.append(label)

                with st.expander("📚 Sources & passages used"):
                    st.markdown("**Source references**")
                    for source in sources:
                        st.markdown(f"- {source}")
                    st.markdown("---")
                    for idx, doc in enumerate(documents, start=1):
                        metadata = doc.metadata or {}
                        source = metadata.get("source_file") or metadata.get("source") or "Model Tenancy Act, 2021"
                        page = metadata.get("page") or metadata.get("page_number")
                        st.markdown(
                            f"**Passage {idx} · {source}"
                            + (f" · Page {page}" if page else "")
                            + "**"
                        )
                        st.write(doc.page_content)
                        st.divider()

            with st.expander("⚙️ Retrieval details"):
                st.caption(f"Query rewrite: {trace['rewritten_query']}")
                st.caption(
                    f"Hybrid retrieval: {trace['retrieved']} candidates → "
                    f"reranker: {trace['reranked']} → "
                    f"MMR: {trace['final_chunks']} final passages"
                )

        except Exception as exc:
            answer = "An error occurred while answering your question."
            st.error(f"Details: {exc}")

    # Store the answer together with retrieved docs and trace so source panels
    # remain available when Streamlit reruns to display later messages.
    stored_docs = []
    if "documents" in locals():
        for doc in documents:
            stored_docs.append({
                "page_content": doc.page_content,
                "metadata": dict(doc.metadata or {})
            })
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "documents": stored_docs,
        "trace": trace if "trace" in locals() else {}
    })

st.markdown("""
<div style="text-align:center;color:#83919D;font-size:11px;padding:25px 10px 5px;">
  Rental Rights Advisor · RAG + Generative AI<br>
  Model Tenancy Act, 2021 · General document-based information, not legal advice
</div>
""", unsafe_allow_html=True)

st.divider()
st.caption(
    "Model Tenancy Act, 2021 | Hybrid RAG with Qdrant, MiniLM embeddings, "
    "BM25 sparse retrieval, Cross-Encoder reranking, MMR and Gemini"
)

