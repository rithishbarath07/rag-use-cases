from dataclasses import dataclass
from typing import List
import numpy as np
import ollama

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------
# Legal clause schema
# -------------------------------
@dataclass
class Clause:
    id: str
    text: str
    source: str


# -------------------------------
# Load & chunk legal contract
# -------------------------------
def load_contract(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Chunk by sections / clauses
    chunks = [c.strip() for c in content.split("\n---\n") if len(c.strip()) > 50]

    clauses = []
    for i, chunk in enumerate(chunks):
        clauses.append(Clause(
            id=f"clause_{i}",
            text=chunk,
            source=filepath
        ))

    return clauses


# -------------------------------
# TF-IDF Legal Retriever
# -------------------------------
class LegalRAG:
    def __init__(self, clauses: List[Clause]):
        self.clauses = clauses

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.clause_matrix = self.vectorizer.fit_transform(
            [c.text for c in clauses]
        )

    def retrieve(self, query, top_k=3):
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.clause_matrix).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            (self.clauses[i], float(similarities[i]))
            for i in top_indices
            if similarities[i] > 0
        ]


# -------------------------------
# Ollama Clause Extraction
# -------------------------------
def ask_ollama(model_name, query, clauses):
    context = ""
    for c in clauses:
        context += f"""
Clause ID: {c.id}
{c.text}
"""

    prompt = f"""
You are a legal document analysis assistant.
Answer STRICTLY using the clauses below.
Quote the relevant clause text when possible.
Do not provide legal advice.

Clauses:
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


# -------------------------------
# Main Application
# -------------------------------
def main():
    print("=== Legal & Compliance RAG (TF-IDF + Ollama) ===")

    clauses = load_contract(
        "contracts/Master_Service_Agreement_2026.txt"
    )

    rag = LegalRAG(clauses)

    model_name = "phi3"   # llama3 also works well

    while True:
        query = input("\nAsk a legal/compliance question (or 'exit'): ")
        if query.lower() == "exit":
            break

        retrieved = rag.retrieve(query)

        if not retrieved:
            print("No relevant clauses found.")
            continue

        print("\n🔍 Relevant Clauses Identified:")
        for c, score in retrieved:
            print(f"- {c.id} | score={score:.2f}")

        answer = ask_ollama(
            model_name,
            query,
            [c for c, _ in retrieved]
        )

        print("\n⚖️ Answer:")
        print(answer)
        print("-" * 60)


if __name__ == "__main__":
    main()
