"""
RAG Document Chatbot
=====================
A simple Retrieval-Augmented Generation chatbot built with:
- Streamlit (frontend)
- sentence-transformers (Hugging Face embeddings)
- FAISS (vector database)
- Groq API (LLM answer generation)
 
Users upload PDF/TXT documents, the app builds a local vector index,
and questions are answered ONLY from the retrieved document context.
"""
 
import os
import io
import re
import json
import numpy as np
import streamlit as st
 
# ---------------------------------------------------------------------------
# 1. CONFIGURABLE SETTINGS
# ---------------------------------------------------------------------------
 
# Groq model used for answer generation.
# `openai/gpt-oss-120b` is the current recommended production model.
# `openai/gpt-oss-20b` is a smaller/faster alternative.
GROQ_MODEL = "openai/gpt-oss-120b"
 
# Hugging Face sentence-transformer model used to create embeddings.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
 
# Chunking defaults (characters).
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
 
# Number of chunks retrieved per question.
DEFAULT_TOP_K = 4
 
# Maximum size (in MB) accepted per uploaded file.
MAX_FILE_SIZE_MB = 25
 
 
# ---------------------------------------------------------------------------
# 2. GROQ API KEY HANDLING
# ---------------------------------------------------------------------------
 
def get_groq_api_key():
    """Return the Groq API key from st.secrets or the environment, or None."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")
 
 
# ---------------------------------------------------------------------------
# 3. EMBEDDING MODEL (cached once per app process)
# ---------------------------------------------------------------------------
 
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL_NAME)
 
 
# ---------------------------------------------------------------------------
# 4. DOCUMENT TEXT EXTRACTION
# ---------------------------------------------------------------------------
 
def extract_pdf_pages(file_bytes, file_name):
    """
    Extract text from a PDF, page by page.
    Returns: (pages, error_message)
    """
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
 
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError:
        return [], f"'{file_name}' could not be read. The file may be corrupted."
    except Exception as e:
        return [], f"'{file_name}' could not be opened ({e})."
 
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            pass
        if reader.is_encrypted:
            return [], f"'{file_name}' is password-protected and cannot be read."
 
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": i + 1, "text": text.strip()})
 
    non_empty = [p for p in pages if p["text"]]
    if not non_empty:
        return [], (
            f"'{file_name}' has no extractable text. It may be a scanned "
            f"(image-only) PDF. Ordinary PDF libraries cannot read scanned "
            f"pages — that would require OCR, which this basic app does not "
            f"include."
        )
    return pages, None
 
 
def extract_txt(file_bytes, file_name):
    """Decode a TXT file. Returns (text, error_message)."""
    try:
        text = file_bytes.decode("utf-8", errors="ignore").strip()
    except Exception as e:
        return "", f"'{file_name}' could not be decoded as text ({e})."
    if not text:
        return "", f"'{file_name}' is empty."
    return text, None
 
 
# ---------------------------------------------------------------------------
# 5. CHUNKING
# ---------------------------------------------------------------------------
 
def chunk_text(text, chunk_size, chunk_overlap):
    """Split text into overlapping chunks, breaking on whitespace."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
 
    chunks = []
    start = 0
    length = len(text)
    step = max(chunk_size - chunk_overlap, 1)
 
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start += step
 
    return chunks
 
 
# ---------------------------------------------------------------------------
# 6. VECTOR DATABASE (FAISS)
# ---------------------------------------------------------------------------
 
def build_vector_index(all_chunks, embedder):
    """Build a FAISS index from normalized embeddings (cosine similarity)."""
    import faiss
 
    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(
        texts, show_progress_bar=False, convert_to_numpy=True
    ).astype("float32")
 
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index
 
 
def retrieve_chunks(query, index, all_chunks, embedder, top_k):
    """Return the top_k most relevant chunk dicts for a query."""
    import faiss
 
    query_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, min(top_k, len(all_chunks)))
 
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = dict(all_chunks[idx])
        chunk["score"] = float(score)
        results.append(chunk)
    return results
 
 
# ---------------------------------------------------------------------------
# 7. RAG PROMPT + GROQ CALL
# ---------------------------------------------------------------------------
 
def build_prompt(context_chunks, history, question):
    context_text = "\n\n".join(
        f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}"
        for c in context_chunks
    )
    history_text = "\n".join(
        f"{turn['role'].capitalize()}: {turn['content']}" for turn in history[-6:]
    ) or "(no previous messages)"
 
    prompt = f"""Role:
You are a document question-answering assistant. You answer questions using
ONLY the retrieved context below, which comes from documents the user
uploaded.
 
Instructions:
- Answer strictly from the Retrieved Context. Do not use outside knowledge.
- Do not invent, guess, or assume facts that are not in the context.
- If the answer is not present in the context, respond exactly with:
  "I could not find this information in the uploaded documents."
- Use the Conversation History only to understand follow-up questions
  (e.g. "what about the second one?"). Do not treat history as a source
  of facts about the documents.
- Keep the answer clear, complete, and directly responsive to the question.
- Mention the source document(s) when relevant, but never claim a source
  was used unless it appears in the Retrieved Context below.
 
Retrieved Context:
{context_text}
 
Conversation History:
{history_text}
 
User Question:
{question}
 
Answer:"""
    return prompt
 
 
def call_groq(prompt, api_key, model):
    """Call the Groq API. Returns (answer_text, error_message)."""
    from groq import Groq
 
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1024,
        )
        return response.choices[0].message.content, None
 
    except Exception as e:
        msg = str(e).lower()
 
        if "401" in msg or "authentic" in msg or "invalid api key" in msg:
            return None, "Your Groq API key appears to be invalid. Please check it in Settings → Secrets."
 
        if "404" in msg or "does not exist" in msg or "decommissioned" in msg:
            return None, f"The model '{model}' is unavailable or deprecated. Update GROQ_MODEL in app.py to a current model."
 
        if "429" in msg or "rate limit" in msg:
            return None, "Groq's rate limit was reached. Please wait a moment and try again."
 
        if "timeout" in msg:
            return None, "The request to Groq timed out. Please try again."
 
        if "connection" in msg or "network" in msg:
            return None, "Could not reach the Groq API. Please check your internet connection."
 
        return None, f"An unexpected error occurred while contacting Groq: {e}"
 
 
def evaluate_groundedness(question, answer, context_chunks, api_key, model):
    """Evaluate how strongly the answer is supported by retrieved documents."""
    from groq import Groq
 
    context = "\n\n".join(
        f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}"
        for c in context_chunks
    )
 
    prompt = f"""
Evaluate the generated answer against the retrieved document context.
 
Question:
{question}
 
Retrieved Context:
{context}
 
Generated Answer:
{answer}
 
Return ONLY valid JSON:
{{
    "score": 85,
    "explanation": "The answer is strongly supported by the retrieved passages."
}}
 
Score from 0 to 100:
90-100: Strongly supported
70-89: Mostly supported
40-69: Partially supported
0-39: Poorly supported
 
Evaluate only document support, not general factual correctness.
Do not reward unsupported claims.
"""
 
    try:
        client = Groq(api_key=api_key)
 
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
        )
 
        result = response.choices[0].message.content.strip()
        result = result.replace("```json", "").replace("```", "").strip()
 
        data = json.loads(result)
 
        score = max(0, min(100, int(data["score"])))
        explanation = str(data["explanation"])
 
        return score, explanation
 
    except Exception:
        return None, "Groundedness evaluation could not be completed."
 
 
# ---------------------------------------------------------------------------
# 8. SESSION STATE
# ---------------------------------------------------------------------------
 
def init_session_state():
    defaults = {
        "chat_history": [],
        "all_chunks": [],
        "faiss_index": None,
        "kb_ready": False,
        "processed_file_names": [],
        "chunk_size": DEFAULT_CHUNK_SIZE,
        "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "top_k": DEFAULT_TOP_K,
        "groq_model": GROQ_MODEL,
        "using_samples": False,
        "sample_autoloaded": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
 
 
def reset_knowledge_base():
    st.session_state.all_chunks = []
    st.session_state.faiss_index = None
    st.session_state.kb_ready = False
    st.session_state.processed_file_names = []
 
 
def clear_chat():
    st.session_state.chat_history = []
 
 
# ---------------------------------------------------------------------------
# 9. DOCUMENT PROCESSING PIPELINE
# ---------------------------------------------------------------------------
 
def process_uploaded_files(uploaded_files, embedder, chunk_size, chunk_overlap):
    all_chunks = []
    errors = []
    processed_names = []
 
    for file in uploaded_files:
        size_mb = len(file.getvalue()) / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            errors.append(f"'{file.name}' is larger than {MAX_FILE_SIZE_MB} MB and was skipped.")
            continue
 
        ext = file.name.lower().split(".")[-1]
        file_bytes = file.getvalue()
 
        if ext == "pdf":
            pages, error = extract_pdf_pages(file_bytes, file.name)
            if error:
                errors.append(error)
                continue
            chunk_id = 0
            for page in pages:
                for chunk in chunk_text(page["text"], chunk_size, chunk_overlap):
                    chunk_id += 1
                    all_chunks.append({
                        "text": chunk,
                        "source": file.name,
                        "page": page["page"],
                        "chunk_id": chunk_id,
                    })
 
        elif ext == "txt":
            text, error = extract_txt(file_bytes, file.name)
            if error:
                errors.append(error)
                continue
            chunk_id = 0
            for chunk in chunk_text(text, chunk_size, chunk_overlap):
                chunk_id += 1
                all_chunks.append({
                    "text": chunk,
                    "source": file.name,
                    "page": "-",
                    "chunk_id": chunk_id,
                })
        else:
            errors.append(f"'{file.name}' is not a supported file type (only PDF and TXT are supported).")
            continue
 
        processed_names.append(file.name)
 
    return all_chunks, processed_names, errors
 
 
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_docs")
 
 
class SampleFile:
    """Mimics an uploaded file (name + getvalue) for files stored on disk."""
 
    def __init__(self, path):
        self.name = os.path.basename(path)
        self._path = path
 
    def getvalue(self):
        with open(self._path, "rb") as f:
            return f.read()
 
 
def load_sample_files():
    """Return the sample documents bundled in the sample_docs folder."""
    if not os.path.isdir(SAMPLE_DIR):
        return []
    return [
        SampleFile(os.path.join(SAMPLE_DIR, name))
        for name in sorted(os.listdir(SAMPLE_DIR))
        if name.lower().endswith((".pdf", ".txt"))
    ]
 
 
def index_files(files, is_sample=False):
    """Extract, chunk, embed and index the given files. Returns True on success."""
    with st.spinner("Loading embedding model (first run may take a minute)..."):
        embedder = load_embedding_model()
 
    with st.status("Processing documents...", expanded=False) as status:
        all_chunks, processed_names, errors = process_uploaded_files(
            files, embedder,
            st.session_state.chunk_size, st.session_state.chunk_overlap,
        )
 
        for err in errors:
            st.warning(err)
 
        if not all_chunks:
            status.update(label="No usable text found.", state="error")
            st.error("No extractable text was found in the file(s).")
            return False
 
        try:
            index = build_vector_index(all_chunks, embedder)
        except Exception as e:
            status.update(label="Failed to build vector index.", state="error")
            st.error(f"Could not build the vector database: {e}")
            return False
 
        st.session_state.all_chunks = all_chunks
        st.session_state.faiss_index = index
        st.session_state.kb_ready = True
        st.session_state.processed_file_names = processed_names
        st.session_state.using_samples = is_sample
        st.session_state.chat_history = []
        status.update(
            label=f"Ready: {len(processed_names)} document(s), {len(all_chunks)} chunks",
            state="complete",
        )
        return True
 
 
def render_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**{s['source']}**, page {s['page']}")
            st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))
 
 
# ---------------------------------------------------------------------------
# 10. STREAMLIT UI (uses Streamlit's default look)
# ---------------------------------------------------------------------------
 
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,500&family=Inter:wght@400;500;600&display=swap');
 
:root {
    --bg: #FAF8F4;
    --bg-side: #F3EFE8;
    --card: #FFFFFF;
    --maroon: #8B2035;
    --maroon-dark: #741A2C;
    --text: #1C1A19;
    --muted: #6B6560;
    --border: #DDD8D0;
}
 
/* Page */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: var(--bg) !important;
    color: var(--text);
    font-family: 'Inter', sans-serif;
}
[data-testid="stHeader"] { background: var(--bg) !important; border-bottom: 1px solid var(--border); }
[data-testid="stSidebar"] { background: var(--bg-side) !important; border-right: 1px solid var(--border); }
 
/* Serif headings like the reference */
h1, h2, h3 { font-family: 'Source Serif 4', Georgia, serif !important; font-weight: 400 !important; color: var(--text); letter-spacing: -0.01em; }
h1 { font-size: 2.6rem !important; line-height: 1.15 !important; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
 
/* Buttons: primary = maroon, secondary = white with thin border */
.stButton > button {
    border-radius: 6px;
    font-weight: 500;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
}
.stButton > button:hover { border-color: var(--maroon); color: var(--maroon); }
.stButton > button[kind="primary"] {
    background: var(--maroon) !important;
    border: 1px solid var(--maroon) !important;
    color: #fff !important;
}
.stButton > button[kind="primary"]:hover { background: var(--maroon-dark) !important; color: #fff !important; }
 
/* Inputs */
[data-testid="stChatInput"] { background: var(--card) !important; border: 1px solid var(--border); border-radius: 8px; }
[data-baseweb="input"], [data-baseweb="base-input"] { background: var(--card) !important; }
[data-testid="stFileUploaderDropzone"] {
    background: var(--card) !important;
    border: 1px dashed var(--maroon) !important;
    border-radius: 8px;
}
[data-testid="stFileUploaderDropzone"] button { color: var(--maroon) !important; border-color: var(--border) !important; }
 
/* Chat + expanders as white cards */
[data-testid="stChatMessage"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.6rem;
}

[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--border); border-radius: 8px; }

/* Alerts */
.stAlert { border-radius: 8px; border: 1px solid var(--border); }

/* Progress bar */
[data-testid="stProgress"] div[role="progressbar"] > div { background-color: var(--maroon) !important; }

/* Links */
a { color: var(--maroon) !important; }

/* Hide the default user and assistant chat avatars */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    display: none !important;
}
</style>
"""
 
st.set_page_config(page_title="Document Chatbot", page_icon="📄", layout="centered")
init_session_state()
st.markdown(THEME_CSS, unsafe_allow_html=True)
 
st.title("Document Chatbot")
st.caption(
    "Upload PDF or TXT files, then ask questions. "
    "Answers come only from your documents."
)
 
# ---- Sidebar: upload + settings -------------------------------------------
with st.sidebar:
    st.subheader("Documents")
 
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True,
    )
 
    process_clicked = st.button("Process uploaded files", type="primary", use_container_width=True)
    sample_clicked = st.button("Use sample documents", use_container_width=True)
    reset_clicked = st.button("Reset knowledge base", use_container_width=True)
 
    if reset_clicked:
        reset_knowledge_base()
        st.session_state.using_samples = False
        st.success("Knowledge base cleared.")
 
    if sample_clicked:
        index_files(load_sample_files(), is_sample=True)
 
    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF or TXT file first.")
        else:
            index_files(uploaded_files)
 
    # On the first visit, load the bundled sample documents automatically
    # so the app can be tried without uploading anything.
    if not st.session_state.sample_autoloaded:
        st.session_state.sample_autoloaded = True
        if not st.session_state.kb_ready:
            index_files(load_sample_files(), is_sample=True)
 
    if st.session_state.processed_file_names:
        st.caption("Indexed: " + ", ".join(st.session_state.processed_file_names))
 
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        clear_chat()
        st.rerun()
 
    with st.expander("Advanced settings"):
        st.session_state.groq_model = st.text_input(
            "Groq model", value=st.session_state.groq_model,
        )
        st.session_state.chunk_size = st.slider(
            "Chunk size (characters)", 400, 1500, st.session_state.chunk_size, step=50,
        )
        st.session_state.chunk_overlap = st.slider(
            "Chunk overlap (characters)", 0, 400, st.session_state.chunk_overlap, step=25,
        )
        st.session_state.top_k = st.slider(
            "Chunks retrieved per question", 1, 10, st.session_state.top_k,
        )
 
    st.caption("Made by Angajala Dinesh Kartheek")
 
# ---- Main area: chat -------------------------------------------------------
api_key = get_groq_api_key()
if not api_key:
    st.error(
        "No Groq API key found. Add it to Streamlit secrets as GROQ_API_KEY "
        "(App settings → Secrets) or set it as an environment variable."
    )
 
if not st.session_state.kb_ready:
    st.info("Upload documents and click **Process uploaded files** in the sidebar, or click **Use sample documents**.")
elif st.session_state.using_samples and not st.session_state.chat_history:
    st.info(
        "Two sample documents are loaded (AI History and Machine Learning). "
        "Try asking:\n"
        "- What happened at Dartmouth in 1956?\n"
        "- What did Alan Turing propose?\n"
        "- What is the difference between AI and ML?\n"
        "- What are the three types of machine learning?\n"
        "- What is overfitting?\n\n"
        "You can also upload your own files in the sidebar."
    )
 
# Render existing chat history
for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources"):
            render_sources(turn["sources"])
 
# Chat input
question = st.chat_input("Ask a question about your documents...")
 
if question:
    if not api_key:
        st.error("Cannot generate an answer: no Groq API key is configured.")
    elif not st.session_state.kb_ready:
        st.warning("Please process your documents before asking a question.")
    elif not question.strip():
        st.warning("Please enter a non-empty question.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": question, "sources": None})
        with st.chat_message("user"):
            st.markdown(question)
 
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating an answer..."):
                embedder = load_embedding_model()
 
                retrieved = retrieve_chunks(
                    question,
                    st.session_state.faiss_index,
                    st.session_state.all_chunks,
                    embedder,
                    st.session_state.top_k,
                )
 
                prompt = build_prompt(
                    retrieved,
                    st.session_state.chat_history,
                    question,
                )
 
                answer, error = call_groq(
                    prompt,
                    api_key,
                    st.session_state.groq_model,
                )
 
            answer_text = None
            unique_sources = []
 
            if error:
                st.error(error)
 
            else:
                st.markdown(answer)
                answer_text = answer
 
                if retrieved:
                    avg_similarity = float(
                        np.mean([chunk["score"] for chunk in retrieved])
                    )
 
                    with st.spinner("Evaluating answer support..."):
                        confidence, explanation = evaluate_groundedness(
                            question,
                            answer,
                            retrieved,
                            api_key,
                            st.session_state.groq_model,
                        )
 
                    with st.expander("Answer quality"):
                        col1, col2 = st.columns(2)
                        col1.metric("Retrieval similarity", f"{avg_similarity:.3f}")
                        col2.metric(
                            "Groundedness",
                            f"{confidence}/100" if confidence is not None else "Unavailable",
                        )
                        if confidence is not None:
                            st.progress(confidence / 100)
                        st.caption(explanation)
                        st.caption(
                            "Groundedness measures support from retrieved documents. "
                            "It is an AI-generated estimate, not a probability of correctness."
                        )
 
                # Remove duplicate source entries
                seen = set()
                for chunk in retrieved:
                    key = (chunk["source"], chunk["page"])
                    if key not in seen:
                        seen.add(key)
                        unique_sources.append(chunk)
 
                if unique_sources:
                    render_sources(unique_sources)
 
        if answer_text:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer_text,
                "sources": unique_sources if unique_sources else None,
            })
 