
import streamlit as st
import os
import numpy as np
import faiss
import torch

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Thyroid Care AI",
    page_icon="🩺"
)

st.title("🩺 Thyroid Care AI")
st.caption("AI Assistant for Thyroid Health")

PDF_FOLDER = "medical_docs"

# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    llm = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return embedding_model, tokenizer, llm


# ---------------- PDF TEXT EXTRACTION ----------------

def extract_pdf_text():

    documents = []

    if not os.path.exists(PDF_FOLDER):
        return documents

    for filename in os.listdir(PDF_FOLDER):

        if filename.lower().endswith(".pdf"):

            path = os.path.join(PDF_FOLDER, filename)

            reader = PdfReader(path)

            for page_no, page in enumerate(reader.pages):

                text = page.extract_text() or ""

                if text.strip():

                    documents.append({
                        "text": text,
                        "source": filename,
                        "page": page_no + 1
                    })

    return documents


# ---------------- TEXT CHUNKING ----------------

def create_chunks(documents):

    chunks = []

    for document in documents:

        text = document["text"]

        start = 0

        while start < len(text):

            chunk_text = text[start:start + 900]

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "source": document["source"],
                    "page": document["page"]
                })

            start += 750

    return chunks


# ---------------- CREATE FAISS DATABASE ----------------

@st.cache_resource
def create_vector_database():

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    documents = extract_pdf_text()

    chunks = create_chunks(documents)

    if not chunks:
        return embedding_model, None, []

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return embedding_model, index, chunks


# ---------------- RAG ANSWER GENERATION ----------------

def get_answer(question, embedding_model, index, chunks, tokenizer, llm):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    distances, indices = index.search(query_embedding, 3)

    context = ""
    sources = []

    for idx in indices[0]:

        if idx == -1:
            continue

        chunk = chunks[idx]

        context += chunk["text"] + "\n\n"

        sources.append(
            f'{chunk["source"]}, Page {chunk["page"]}'
        )

    if not context.strip():
        return "The medical documents do not contain relevant information for this question."

    prompt = f"""
    Answer the question using only the medical context below.

    If the answer is not present in the context, say:
    "The provided documents do not contain enough information."

    Do not invent medical values.
    Do not diagnose diseases or prescribe medicines.
    Explain medical information in simple language.

    Medical Context:
    {context}

    Question:
    {question}

    Answer:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = llm.generate(
            **inputs,
            max_new_tokens=150,
            num_beams=2
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    answer += "\n\nSources:\n"

    answer += "\n".join(
        f"- {source}" for source in sorted(set(sources))
    )

    answer += "\n\nEducational information only. Please consult a qualified clinician."

    return answer


# ---------------- INITIALIZE APPLICATION ----------------

@st.cache_resource
def initialize_rag():

    embedding_model, index, chunks = create_vector_database()

    tokenizer, llm = load_models()[1:]

    return embedding_model, index, chunks, tokenizer, llm


with st.spinner("Loading medical knowledge and AI models..."):

    embedding_model, index, chunks, tokenizer, llm = initialize_rag()


if index is None:

    st.warning(
        "No readable medical PDFs found. "
        "Please add trusted PDF documents inside the medical_docs folder."
    )

else:

    st.success(f"Medical knowledge loaded: {len(chunks)} text chunks")


# ---------------- CHAT INTERFACE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Ask your thyroid-related question...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if index is None:

            answer = "Please add trusted thyroid medical PDFs to the medical_docs folder first."

        else:

            with st.spinner("Searching medical documents..."):

                answer = get_answer(
                    question,
                    embedding_model,
                    index,
                    chunks,
                    tokenizer,
                    llm
                )

        st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

import streamlit as st
import re
from pypdf import PdfReader

st.subheader("Upload Your Thyroid Blood Report")

uploaded_file = st.file_uploader(
    "Upload your thyroid report",
    type=["pdf"]
)

if uploaded_file is not None:

    pdf_reader = PdfReader(uploaded_file)

    report_text = ""

    for page in pdf_reader.pages:
        report_text += page.extract_text() or ""

    st.success("PDF uploaded successfully!")

    # Extract thyroid test values
    test_names = ["TSH", "FT3", "FT4", "T3", "T4"]

    results = {}

    for test in test_names:

        pattern = (
            r"\b" + test +
            r"\b\s*[:\-]?\s*"
            r"([0-9]+(?:\.[0-9]+)?)"
        )

        match = re.search(
            pattern,
            report_text,
            re.IGNORECASE
        )

        if match:
            results[test] = match.group(1)
        else:
            results[test] = "Not found"

    st.subheader("Extracted Thyroid Values")

    for test, value in results.items():
        st.write(f"**{test}:** {value}")

    with st.expander("View extracted PDF text"):
        st.text(report_text)

