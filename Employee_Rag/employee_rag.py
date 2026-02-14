from dataclasses import dataclass
from typing import List
import numpy as np
import ollama

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------
# Document schema (same as yours)
# -------------------------------
@dataclass
class Document:
    id: str
    text: str
    source: str = ""


# ---------------------------------
# Load & chunk internal policy docs
# ---------------------------------
def load_policy_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Chunking strategy: paragraph-based
    chunks = [c.strip() for c in content.split("\n\n") if len(c.strip()) > 20]

    docs = []
    for i, chunk in enumerate(chunks):
        docs.append(Document(
            id=f"policy_chunk_{i}",
            text=chunk,
            source=filepath
        ))

    return docs


# ---------------------------------
# TF-IDF based Retriever (R in RAG)
# ---------------------------------
class SimpleTfidfRAG:
    def __init__(self, docs: List[Document]):
        self.docs = docs

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.doc_matrix = self.vectorizer.fit_transform(
            [d.text for d in docs]
        )

    def retrieve(self, query, top_k=3):
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.doc_matrix).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            (self.docs[i], float(similarities[i]))
            for i in top_indices
            if similarities[i] > 0
        ]


# ---------------------------------
# Ollama Generation (G in RAG)
# ---------------------------------
def ask_ollama(model_name, query, context):
    prompt = f"""
You are an internal company assistant.
Use ONLY the context below to answer the question.
If the answer is not present, say:
"Information not found in internal documents."

Context:
{context}

Question:
{query}

Answer:
"""

    response = ollama.generate(
        model=model_name,
        prompt=prompt
    )

    return response["response"]


# ---------------------------------
# Main Application
# ---------------------------------
def main():
    print("=== Internal Employee RAG (TF-IDF + Ollama) ===")

    docs = load_policy_file("policies/Remote_Work_Policy_2026.txt")
    rag = SimpleTfidfRAG(docs)

    model_name = "phi3"   # can be llama3, mistral, etc.

    while True:
        query = input("\nAsk an internal policy question (or 'exit'): ")
        if query.lower() == "exit":
            break

        retrieved = rag.retrieve(query)

        if not retrieved:
            print("No relevant policy information found.")
            continue

        # Combine retrieved chunks into context
        context = "\n\n".join([doc.text for doc, _ in retrieved])

        print("\n🧠 Retrieved Policy Chunks:")
        for doc, score in retrieved:
            print(f"- {doc.id} | score={score:.2f}")

        answer = ask_ollama(model_name, query, context)

        print("\n✅ Final Answer:")
        print(answer)
        print("-" * 40)


if __name__ == "__main__":
    main()
