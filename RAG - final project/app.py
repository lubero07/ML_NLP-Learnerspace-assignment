import streamlit as st
import os
from main import load_docs, chunk_docs, create_vector_db, ask_assistant

st.set_page_config(page_title="IITB Insti-Assist", page_icon="🤖", layout="centered")
@st.cache_resource
def initialize_system():
    docs = load_docs()
    chunks = chunk_docs(docs)
    index, model = create_vector_db(chunks)
    return index, model, chunks

st.title("🤖 IITB Insti-Assist")
st.caption("Your RAG-powered companion for Academic Calendars and UG Rulebooks")
st.write("---")

if not os.getenv("GEMINI_API_KEY"):
    st.error("🔑 GEMINI_API_KEY environment variable is missing! Please set it in your terminal before running the app.")
    st.stop()

with st.spinner("Initializing FAISS Index and loading embedding models..."):
    index, model, chunks = initialize_system()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            st.caption(f"📚 **Sources:** {', '.join(message['sources'])}")

if user_query := st.chat_input("Ask me anything about IITB deadlines or rules..."):
    st.chat_message("user").markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = ask_assistant(user_query, index, model, chunks)
            
            st.markdown(answer)
            if sources:
                st.caption(f"📚 **Sources:** {', '.join(sources)}")                
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})