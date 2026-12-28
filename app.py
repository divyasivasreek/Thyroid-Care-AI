
import streamlit as st
import os
import numpy as np
import faiss
import torch

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Thyroid Care AI",
    page_icon="🦋",
    layout="wide"
)


# --------------------------------
# 2. CUSTOM UI
# --------------------------------

st.title("🦋 Thyroid Care AI")
st.subheader("Your AI-Powered Thyroid Health Assistant")

st.write(
    "Ask questions about thyroid health and "
    "understand your thyroid reports."
)

st.divider()


# --------------------------------
# 3. LOAD AI MODELS
# --------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_generation_model():

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    return tokenizer, model


with st.spinner("Loading AI models..."):
    embedding_model = load_embedding_model()
    tokenizer, generation_model = load_generation_model()


# --------------------------------
# 4. READ MEDICAL PDF DOCUMENTS
# --------------------------------

def read_pdf(file_path):

    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# --------------------------------
# 5. SPLIT TEXT INTO CHUNKS
# --------------------------------

def split_text(text, chunk_size=500):

    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# --------------------------------
# 6. LOAD REFERENCE DOCUMENTS
# --------------------------------

@st.cache_resource
def load_documents():

    folder = "medical_docs"

    all_chunks = []

    if os.path.exists(folder):

        for filename in os.listdir(folder):

            if filename.lower().endswith(".pdf"):

                file_path = os.path.join(
                    folder, filename
                )

                pdf_text = read_pdf(file_path)

                chunks = split_text(pdf_text)

                all_chunks.extend(chunks)

    return all_chunks


documents = load_documents()


# --------------------------------
# 7. CREATE FAISS VECTOR DATABASE
# --------------------------------

@st.cache_resource
def create_vector_database(_model, docs):

    if not docs:
        return None

    embeddings = _model.encode(
        docs,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype("float32")

    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


vector_index = create_vector_database(
    embedding_model,
    documents
)


# --------------------------------
# 8. RETRIEVE RELEVANT INFORMATION
# --------------------------------

def retrieve_information(question):

    if vector_index is None:
        return ""

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(question_embedding)

    scores, indices = vector_index.search(
        question_embedding,
        k=min(3, len(documents))
    )

    relevant_text = []

    for idx in indices[0]:

        if idx >= 0:
            relevant_text.append(documents[idx])

    return "\n".join(relevant_text)


# --------------------------------
# 9. GENERATE AI RESPONSE
# --------------------------------

def generate_answer(question, context):

    prompt = f"""
    You are a thyroid health information assistant.

    Answer the question using the provided medical context.

    If the context does not contain enough information,
    clearly say that you do not have enough information.

    Do not provide a medical diagnosis or prescribe medicines.

    Medical Context:
    {context}

    Question:
    {question}

    Answer:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.no_grad():

        outputs = generation_model.generate(
            **inputs,
            max_new_tokens=150,
            num_beams=2
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer


# --------------------------------
# 10. PATIENT REPORT UPLOAD
# --------------------------------

st.header("📄 Upload Your Thyroid Report")

uploaded_file = st.file_uploader(
    "Upload your thyroid report (PDF)",
    type=["pdf"]
)

report_text = ""

if uploaded_file is not None:

    try:

        reader = PdfReader(uploaded_file)

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                report_text += page_text + "\n"

        st.success("Thyroid report uploaded successfully!")

        with st.expander("View extracted report text"):
            st.write(report_text)

    except Exception as e:
        st.error(f"Unable to read PDF: {e}")


# --------------------------------
# 11. CHATBOT INTERFACE
# --------------------------------

st.divider()

st.header("💬 Ask Your Thyroid Questions")

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# User input

question = st.chat_input(
    "Ask something about thyroid..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Generating answer..."):

            context = retrieve_information(question)

            # Add uploaded patient report when available

            if report_text:
                context += "\nPatient Report:\n" + report_text[:3000]

            if context.strip():

                answer = generate_answer(
                    question,
                    context
                )

            else:

                answer = (
                    "No thyroid reference documents were found. "
                    "Please add medical PDF documents to the "
                    "medical_docs folder."
                )

            st.write(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# --------------------------------
# 12. SIDEBAR
# --------------------------------

with st.sidebar:

    st.title("🦋 Thyroid Care AI")

    st.write("Your thyroid health companion.")

    st.divider()

    st.write("Features:")

    st.write("✔ Medical PDF Knowledge Base")
    st.write("✔ AI-Powered Chatbot")
    st.write("✔ FAISS Document Retrieval")
    st.write("✔ Thyroid Report Upload")

    st.divider()

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()

from openai import OpenAI
import streamlit as st

client = OpenAI(
    api_key=st.secrets["OPENAI_API_KEY"]
)

def generate_answer(question, context):

    response = client.responses.create(
        model="gpt-5.5",
        instructions="""
        You are Thyroid Care AI.
        Answer thyroid-related questions clearly.
        Use the provided medical context.
        Do not diagnose or prescribe medicines.
        If information is insufficient, say so.
        """,
        input=f"""
        Medical Context:
        {context}

        User Question:
        {question}
        """
    )

    return response.output_text

    st.caption(
        "This chatbot provides educational information "
        "and does not replace professional medical advice."
    )
