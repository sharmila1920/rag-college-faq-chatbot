"""
llm.py

Handles the actual call to the LLM (Groq API, using Llama models which are
free to use with a Groq API key). The important part for this assignment is
the system prompt - it has to force the model to only use the retrieved
context and refuse to answer if the context doesn't have it.
"""

import os
from groq import Groq

GROQ_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """You are a helpful assistant for a college FAQ chatbot.
Answer using only the retrieved context below. Do not use any outside or
general knowledge, even if you know the answer.

If the context does not contain enough information to answer the question,
reply exactly with: "I could not find this information in the provided dataset."

Do not invent facts, numbers, or details that are not present in the context.
Keep answers short and to the point.
"""


def get_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not set. Get a free key from https://console.groq.com "
            "and set it as an environment variable before running the app."
        )
    return Groq(api_key=api_key)


def build_context_block(retrieved_docs):
    if not retrieved_docs:
        return "No relevant context was found."

    parts = []
    for i, doc in enumerate(retrieved_docs, start=1):
        parts.append(f"[{i}] Q: {doc['question']}\nA: {doc['answer']}")
    return "\n\n".join(parts)


def generate_answer(question, retrieved_docs, client=None):
    if client is None:
        client = get_client()

    context = build_context_block(retrieved_docs)

    user_prompt = f"""Context:
{context}

Question: {question}

Answer the question using ONLY the context above."""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=300,
    )

    return response.choices[0].message.content.strip()
