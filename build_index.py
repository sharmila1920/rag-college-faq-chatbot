"""
build_index.py

Takes the documents from load_data.py, embeds them with a sentence-transformers
model and stores everything in a FAISS index so we can do similarity search
later in app.py.

I'm caching the embedding model and the index as module level globals so that
Streamlit doesn't reload/re-embed everything on every rerun (it reruns the
whole script on every interaction, which would be painfully slow otherwise).
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from load_data import load_dataset, build_documents

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # small + fast, good enough for a FAQ dataset


class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.documents = []

    def build(self, documents):
        self.documents = documents
        texts = [doc["text"] for doc in documents]

        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype("float32")

        # normalize so inner product behaves like cosine similarity
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        return self

    def search(self, query, top_k=3):
        if self.index is None:
            raise ValueError("Index has not been built yet. Call build() first.")

        query_vec = self.model.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = self.documents[idx]
            results.append({
                "score": float(score),
                "question": doc["question"],
                "answer": doc["answer"],
                "category": doc["category"],
            })
        return results


def get_vector_store():
    """Helper used by app.py - loads data, builds documents and the index in one go."""
    df = load_dataset()
    documents = build_documents(df)

    store = VectorStore()
    store.build(documents)
    return store


if __name__ == "__main__":
    store = get_vector_store()
    test_query = "how much is the hostel fee"
    results = store.search(test_query, top_k=3)

    print(f"Query: {test_query}\n")
    for r in results:
        print(f"[score={r['score']:.3f}] {r['question']}")
        print(f"   -> {r['answer']}\n")
