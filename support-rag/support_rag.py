from dataclasses import dataclass
from typing import List
import numpy as np
import ollama

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------
# Ticket schema
# -------------------------------
@dataclass
class Ticket:
    id: str
    issue: str
    resolution: str


# -------------------------------
# Load & chunk closed tickets
# -------------------------------
def load_closed_tickets(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    raw_tickets = content.split("\n---\n")
    tickets = []

    for raw in raw_tickets:
        lines = raw.strip().split("\n")

        if len(lines) < 5:
            continue

        ticket_id = lines[0].replace("Ticket ID:", "").strip()

        issue_text = ""
        resolution_text = ""

        mode = None
        for line in lines:
            if line.startswith("Issue:"):
                mode = "issue"
                continue
            if line.startswith("Resolution:"):
                mode = "resolution"
                continue

            if mode == "issue":
                issue_text += line + " "
            elif mode == "resolution":
                resolution_text += line + " "

        tickets.append(Ticket(
            id=ticket_id,
            issue=issue_text.strip(),
            resolution=resolution_text.strip()
        ))

    return tickets


# -------------------------------
# TF-IDF Retriever
# -------------------------------
class TicketRAG:
    def __init__(self, tickets: List[Ticket]):
        self.tickets = tickets

        # Combine issue + resolution for better matching
        corpus = [
            t.issue + " " + t.resolution
            for t in tickets
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.ticket_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query, top_k=3):
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.ticket_matrix).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            (self.tickets[i], float(similarities[i]))
            for i in top_indices
            if similarities[i] > 0
        ]


# -------------------------------
# Ollama Draft Response
# -------------------------------
def ask_ollama(model_name, query, tickets):
    context = ""
    for t in tickets:
        context += f"""
Past Ticket {t.id}
Issue:
{t.issue}

Resolution:
{t.resolution}
"""

    prompt = f"""
You are a customer support assistant.
Based ONLY on the past ticket resolutions below,
draft a suggested response for the support agent.

Do not invent solutions.
Use professional and empathetic tone.

Past Resolutions:
{context}

New Ticket:
{query}

Suggested Agent Reply:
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
    print("=== Customer Support Ticket RAG (TF-IDF + Ollama) ===")

    tickets = load_closed_tickets("tickets/closed_tickets.txt")
    rag = TicketRAG(tickets)

    model_name = "phi3"

    while True:
        query = input("\nNew support ticket (or 'exit'): ")
        if query.lower() == "exit":
            break

        retrieved = rag.retrieve(query)

        if not retrieved:
            print("No similar past tickets found.")
            continue

        print("\n🔍 Similar Past Tickets:")
        for t, score in retrieved:
            print(f"- Ticket {t.id} | score={score:.2f}")

        suggested_reply = ask_ollama(
            model_name,
            query,
            [t for t, _ in retrieved]
        )

        print("\n✉️ Suggested Agent Reply:")
        print(suggested_reply)
        print("-" * 50)


if __name__ == "__main__":
    main()
