
import streamlit as st

st.set_page_config(
    page_title="Thyroid Care AI",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Thyroid Care AI")
st.caption("Your AI Assistant for Thyroid Health")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("Ask your thyroid-related question..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)

    response = "Your chat interface is ready! We will connect the RAG medical knowledge system next."

    with st.chat_message("assistant"):
        st.write(response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
