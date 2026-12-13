"""
app.py

Streamlit front-end for the RAG chatbot. Run with:
    streamlit run app.py

Make sure GROQ_API_KEY is set in your environment (or in a .env file) before
running this, otherwise the LLM call will fail.
"""

import streamlit as st
from dotenv import load_dotenv

from build_index import get_vector_store
from llm import generate_answer, get_client

load_dotenv()

st.set_page_config(page_title="College FAQ Chatbot", page_icon="🎓", layout="centered")

st.title("🎓 College FAQ Chatbot")
st.caption("Ask me anything about admissions, fees, hostel, placements, etc. "
           "I only answer from the college FAQ dataset - if it's not in there, I'll say so.")


# cache the heavy stuff so it isn't rebuilt on every single interaction
@st.cache_resource
def load_store():
    return get_vector_store()


@st.cache_resource
def load_llm_client():
    return get_client()


try:
    store = load_store()
except Exception as e:
    st.error(f"Failed to load/build the vector index: {e}")
    st.stop()

try:
    client = load_llm_client()
    llm_ready = True
except Exception as e:
    client = None
    llm_ready = False
    st.warning(
        "GROQ_API_KEY is not set, so I can't call the LLM right now. "
        "You can still see what context would be retrieved below, but no "
        "generated answer will be shown until the key is configured."
    )

if "history" not in st.session_state:
    st.session_state.history = []

top_k = st.sidebar.slider("Number of records to retrieve (top-k)", 1, 5, 3)
show_sources = st.sidebar.checkbox("Show retrieved sources", value=True)

# render past conversation
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if show_sources and turn.get("sources"):
            with st.expander("Sources used"):
                for s in turn["sources"]:
                    st.markdown(f"**{s['question']}** (score: {s['score']:.3f})")
                    st.write(s["answer"])

user_question = st.chat_input("Type your question here...")

if user_question:
    with st.chat_message("user"):
        st.write(user_question)

    retrieved = store.search(user_question, top_k=top_k)

    if llm_ready:
        answer = generate_answer(user_question, retrieved, client=client)
    else:
        answer = "(LLM not configured - set GROQ_API_KEY to get a real generated answer.)"

    with st.chat_message("assistant"):
        st.write(answer)
        if show_sources and retrieved:
            with st.expander("Sources used"):
                for s in retrieved:
                    st.markdown(f"**{s['question']}** (score: {s['score']:.3f})")
                    st.write(s["answer"])

    st.session_state.history.append({
        "question": user_question,
        "answer": answer,
        "sources": retrieved,
    })

st.sidebar.markdown("---")
st.sidebar.markdown("Built for college assignment - RAG based FAQ chatbot")
