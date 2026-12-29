
import os
import re
import io
import json
import hashlib
from pathlib import Path

import streamlit as st
import numpy as np
import faiss

from groq import Groq
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

CACHE_DIR = Path(".knowledge_cache")
CACHE_DIR.mkdir(exist_ok=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile"
]

FALLBACK = (
    "I cannot find the intended information from the uploaded documents"
)


# ============================================================
# 2. CUSTOM UI DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F7F8FA;
    color: #20242B;
}

[data-testid="stSidebar"] {
    background-color: #EEF1F4;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.stChatMessage {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DOCUMENT EXTRACTION
# ============================================================

def extract_pdf(file):

    records = []

    reader = PdfReader(io.BytesIO(file.getvalue()))

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            records.append({
                "text": text,
                "document": file.name,
                "page": page_number,
                "section": "PDF page",
                "year": extract_year(file.name)
            })

    return records


def extract_docx(file):

    records = []

    document = Document(io.BytesIO(file.getvalue()))

    current_heading = "Document body"
    paragraphs = []

    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if not text:
            continue

        style = paragraph.style.name.lower()

        if "heading" in style:

            if paragraphs:

                records.append({
                    "text": "\n".join(paragraphs),
                    "document": file.name,
                    "page": None,
                    "section": current_heading,
                    "year": extract_year(file.name)
                })

                paragraphs = []

            current_heading = text

        else:
            paragraphs.append(text)

    if paragraphs:

        records.append({
            "text": "\n".join(paragraphs),
            "document": file.name,
            "page": None,
            "section": current_heading,
            "year": extract_year(file.name)
        })

    # Extract tables

    for table_number, table in enumerate(document.tables, start=1):

        rows = []

        for row in table.rows:

            rows.append(
                " | ".join(cell.text for cell in row.cells)
            )

        records.append({
            "text": "\n".join(rows),
            "document": file.name,
            "page": None,
            "section": f"Table {table_number}",
            "year": extract_year(file.name)
        })

    return records


def extract_text_file(file):

    text = file.getvalue().decode(
        "utf-8",
        errors="replace"
    )

    records = []

    current_heading = "Document body"
    paragraphs = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        is_heading = (
            line.startswith("#")
            or (
                line.isupper()
                and len(line) < 100
                and len(line) > 2
            )
        )

        if is_heading:

            if paragraphs:

                records.append({
                    "text": "\n".join(paragraphs),
                    "document": file.name,
                    "page": None,
                    "section": current_heading,
                    "year": extract_year(file.name)
                })

                paragraphs = []

            current_heading = line.lstrip("#").strip()

        else:
            paragraphs.append(line)

    if paragraphs:

        records.append({
            "text": "\n".join(paragraphs),
            "document": file.name,
            "page": None,
            "section": current_heading,
            "year": extract_year(file.name)
        })

    return records


def extract_year(filename):

    match = re.search(r"(19|20)\d{2}", filename)

    return int(match.group()) if match else None


def extract_document(file):

    extension = Path(file.name).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file)

    elif extension == ".docx":
        return extract_docx(file)

    elif extension in [".txt", ".md"]:
        return extract_text_file(file)

    return []


# ============================================================
# 4. DOCUMENT CHUNKING
# ============================================================

def create_chunks(records, chunk_size=1000, overlap=150):

    chunks = []

    for record in records:

        text = record["text"]

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            if end < len(text):

                boundary = text.rfind(
                    " ",
                    start + int(chunk_size * 0.7),
                    end
                )

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunk = record.copy()

                chunk["text"] = chunk_text

                chunks.append(chunk)

            if end >= len(text):
                break

            start = max(end - overlap, start + 1)

    return chunks


# ============================================================
# 5. EMBEDDING MODEL
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model...")

def load_embedding_model():

    return SentenceTransformer(EMBEDDING_MODEL)


# ============================================================
# 6. DOCUMENT FINGERPRINT
# ============================================================

def calculate_fingerprint(files):

    hasher = hashlib.sha256()

    for file in sorted(files, key=lambda x: x.name):

        hasher.update(file.name.encode())

        hasher.update(file.getvalue())

    hasher.update(EMBEDDING_MODEL.encode())

    return hasher.hexdigest()


# ============================================================
# 7. FAISS INDEX CREATION AND CACHING
# ============================================================

def create_faiss_index(files):

    fingerprint = calculate_fingerprint(files)

    index_path = CACHE_DIR / f"{fingerprint}.faiss"

    metadata_path = CACHE_DIR / f"{fingerprint}.json"

    # Load existing index

    if index_path.exists() and metadata_path.exists():

        index = faiss.read_index(str(index_path))

        with open(metadata_path, "r", encoding="utf-8") as f:

            chunks = json.load(f)

        return index, chunks, True

    # Extract documents

    all_records = []

    for file in files:

        records = extract_document(file)

        all_records.extend(records)

    # Create chunks

    chunks = create_chunks(all_records)

    if not chunks:

        raise ValueError("No readable document content found.")

    # Generate embeddings

    embedding_model = load_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    # Create FAISS index

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Save index and metadata

    faiss.write_index(index, str(index_path))

    with open(metadata_path, "w", encoding="utf-8") as f:

        json.dump(chunks, f, ensure_ascii=False)

    return index, chunks, False


# ============================================================
# 8. DOCUMENT RETRIEVAL
# ============================================================

def search_documents(
    question,
    index,
    chunks,
    selected_document,
    selected_section,
    top_k=6
):

    embedding_model = load_embedding_model()

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        min(len(chunks), len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        # Document filter

        if (
            selected_document != "All documents"
            and chunk["document"] != selected_document
        ):
            continue

        # Section filter

        if (
            selected_section != "All sections"
            and chunk["section"] != selected_section
        ):
            continue

        results.append({
            "score": float(score),
            "metadata": chunk
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]


# ============================================================
# 9. GROQ AI RESPONSE
# ============================================================

def generate_answer(question, results, api_key, model):

    if not results:
        return FALLBACK

    context = ""

    for number, result in enumerate(results, start=1):

        metadata = result["metadata"]

        context += f"""

SOURCE [{number}]

Document: {metadata['document']}
Page: {metadata['page']}
Section: {metadata['section']}
Year: {metadata['year']}

EXACT DOCUMENT TEXT:

{metadata['text']}

--------------------------------
"""

    client = Groq(api_key=api_key)

    system_prompt = f"""
You are an Enterprise Knowledge Assistant.

STRICT RULES:

1. Answer ONLY using the provided document sources.
2. Never use your general knowledge.
3. Never guess or assume information.
4. Never create synthetic technical information.
5. If the answer is not explicitly available,
   return exactly:

   "{FALLBACK}"

6. Cite source references such as [SOURCE 1].
7. Every factual statement must have a source reference.
8. Do not invent document names, pages, years or sections.
9. If the source information is insufficient, use the fallback.
10. Keep answers clear and technically accurate.
"""

    response = client.chat.completions.create(

        model=model,

        temperature=0,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": f"""
QUESTION:

{question}

UPLOADED DOCUMENT SOURCES:

{context}
"""
            }
        ]
    )

    return response.choices[0].message.content.strip()


# ============================================================
# 10. SIDEBAR
# ============================================================

st.sidebar.title("Knowledge Assistant")

st.sidebar.subheader("Upload documents")

uploaded_files = st.sidebar.file_uploader(

    "Upload multiple documents",

    type=["pdf", "docx", "txt", "md"],

    accept_multiple_files=True

)

st.sidebar.divider()

st.sidebar.subheader("Search filters")

selected_document = st.sidebar.selectbox(

    "Select document",

    ["All documents"] +
    ([f.name for f in uploaded_files] if uploaded_files else [])

)

st.sidebar.divider()

st.sidebar.subheader("Groq model")

selected_model = st.sidebar.selectbox(

    "Select AI model",

    GROQ_MODELS,

    index=0

)

api_key = st.sidebar.text_input(

    "Groq API Key",

    type="password",

    value=os.getenv("GROQ_API_KEY", "")

)

st.sidebar.caption(
    "You can also configure GROQ_API_KEY in Streamlit Secrets."
)


# ============================================================
# 11. MAIN APPLICATION
# ============================================================

st.title("Enterprise Knowledge Assistant")

st.caption(
    "Intelligent document search and knowledge retrieval"
)

st.divider()

index = None
chunks = None

selected_section = "All sections"

if uploaded_files:

    try:

        with st.spinner(
            "Analyzing documents and preparing knowledge base..."
        ):

            index, chunks, cached = create_faiss_index(
                uploaded_files
            )

        if cached:

            st.success(
                f"Existing knowledge index loaded: {len(chunks)} chunks"
            )

        else:

            st.success(
                f"Documents processed successfully: {len(chunks)} chunks"
            )

        # Section filter

        available_sections = sorted({

            chunk["section"]

            for chunk in chunks

            if (
                selected_document == "All documents"
                or chunk["document"] == selected_document
            )

        })

        selected_section = st.sidebar.selectbox(

            "Select section / heading",

            ["All sections"] + available_sections

        )

        st.sidebar.info(
            f"Documents uploaded: {len(uploaded_files)}"
        )

        st.sidebar.info(
            f"Knowledge chunks: {len(chunks)}"
        )

    except Exception as error:

        st.error(f"Document processing error: {error}")

        st.stop()

else:

    st.info(
        "Please upload your documents from the sidebar to begin."
    )


# ============================================================
# 12. CHAT HISTORY
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View source documents"):

                for source in message["sources"]:

                    st.markdown(
                        f"""
                        **Document:** {source['document']}

                        **Page:** {source['page']}

                        **Section:** {source['section']}

                        **Year:** {source['year']}
                        """
                    )

                    st.code(
                        source["text"],
                        language="text"
                    )


# ============================================================
# 13. USER QUESTION AND ANSWER
# ============================================================

question = st.chat_input(
    "Ask anything about your uploaded documents...",
    disabled=not bool(uploaded_files)
)

if question:

    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        if not api_key:

            answer = "Please enter your Groq API key in the sidebar."

            sources = []

            st.warning(answer)

        else:

            try:

                with st.spinner("Searching your knowledge base..."):

                    results = search_documents(

                        question,

                        index,

                        chunks,

                        selected_document,

                        selected_section

                    )

                    # Similarity threshold

                    if not results or results[0]["score"] < 0.20:

                        answer = FALLBACK

                        sources = []

                    else:

                        answer = generate_answer(

                            question,

                            results,

                            api_key,

                            selected_model

                        )

                        sources = [

                            result["metadata"]

                            for result in results

                        ]

                st.markdown(answer)

                if sources:

                    with st.expander(
                        "Source excerpts and metadata",
                        expanded=True
                    ):

                        for source in sources:

                            st.markdown(
                                f"""
                                **Document:** {source['document']}

                                **Page:** {source['page']}

                                **Section:** {source['section']}

                                **Year:** {source['year']}
                                """
                            )

                            st.code(
                                source["text"],
                                language="text"
                            )

            except Exception as error:

                answer = f"Error generating response: {error}"

                sources = []

                st.error(answer)

    st.session_state.messages.append({

        "role": "assistant",

        "content": answer,

        "sources": sources

    })


# ============================================================
# 14. CLEAR CHAT
# ============================================================

st.sidebar.divider()

if st.sidebar.button("Clear conversation"):

    st.session_state.messages = []

    st.rerun()
