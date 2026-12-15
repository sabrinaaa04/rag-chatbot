import json
import os
import re

import faiss
import numpy as np
import ollama
from rank_bm25 import BM25Okapi

from build_index import CHUNKS_PATH, EMBED_MODEL, INDEX_PATH, embed

# Modell beim Start wählbar, z. B.: LLM_MODEL=qwen3.5:4b python app.py
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:3b")
TOP_K = 6  # Anzahl der Abschnitte, die dem Modell gegeben werden
SEARCH_MODE = os.environ.get("SEARCH_MODE", "hybrid")  # "hybrid" oder "vector"


def tokenize(text):
    """Zerlegt Text in kleingeschriebene Wörter für die Stichwortsuche."""
    return re.findall(r"\w+", text.lower())


def make_store(chunks, index=None):
    """Bündelt alles, was die Suche braucht: Abschnitte, FAISS-Index und BM25-Index.

    Ohne fertigen Index werden die Embeddings hier neu berechnet
    (z. B. für ein in der Weboberfläche hochgeladenes PDF).
    """
    if index is None:
        vectors = embed([c["text"] for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
    return {"chunks": chunks, "index": index, "bm25": BM25Okapi([tokenize(c["text"]) for c in chunks])}


# Standard: Prüfungsordnung + Modulhandbuch aus build_index.py
with open(CHUNKS_PATH, encoding="utf-8") as f:
    DEFAULT_STORE = make_store(json.load(f), faiss.read_index(INDEX_PATH))


def search(question, k=TOP_K, candidates=20, store=None):
    """Hybrid-Suche: Vektorsuche + BM25, abwechselnd zusammengeführt (Interleaving)."""
    store = store or DEFAULT_STORE
    chunks, index, bm25 = store["chunks"], store["index"], store["bm25"]
    candidates = min(candidates, len(chunks))

    # 1) Bedeutungssuche mit Embeddings
    q = np.array(ollama.embed(model=EMBED_MODEL, input=[question])["embeddings"], dtype="float32")
    faiss.normalize_L2(q)
    _, vec_ids = index.search(q, candidates)
    vector_ranking = [int(i) for i in vec_ids[0]]
    if SEARCH_MODE == "vector":
        return [{**chunks[i], "method": "Vektor"} for i in vector_ranking[:k]]

    # 2) Stichwortsuche mit BM25
    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_ranking = [int(i) for i in np.argsort(bm25_scores)[::-1][:candidates]]

    # 3) Abwechselnd je einen Treffer aus beiden Listen nehmen (ohne Doppelte)
    found = {}  # Abschnitt-Nummer -> womit gefunden
    for vec_i, bm_i in zip(vector_ranking, bm25_ranking):
        for i, method in ((vec_i, "Vektor"), (bm_i, "BM25")):
            if i in found:
                if found[i] != method:
                    found[i] = "beide"
            elif len(found) < k:
                found[i] = method
        if len(found) >= k:
            break
    return [{**chunks[i], "method": m} for i, m in found.items()]


def ask_llm(prompt):
    """Schickt einen Prompt an das lokale Sprachmodell."""
    extra = {}
    if LLM_MODEL.startswith("qwen3"):
        extra["think"] = False  # Qwen 3.x: Denkprozess abschalten, nur die Antwort ausgeben
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},  # möglichst gleiche Antworten bei gleicher Frage
        **extra,
    )
    return response["message"]["content"]


def answer_without_rag(question):
    return ask_llm(question)


def answer_with_rag(question, store=None):
    hits = search(question, store=store)
    context = "\n\n".join(
        f"[{n}] ({h['source']}, S. {h['page']}): {h['text']}" for n, h in enumerate(hits, 1)
    )
    prompt = f"""Beantworte die Frage ausschließlich mit Hilfe der folgenden Textabschnitte.
Nenne am Ende die Nummern der Abschnitte, die du verwendet hast, z. B. [1].
Wenn die Antwort nicht in den Abschnitten steht, antworte genau mit:
"Das kann ich anhand der Dokumente nicht beantworten."

Textabschnitte:
{context}

Frage: {question}
Antwort:"""
    return ask_llm(prompt), hits


if __name__ == "__main__":
    while True:
        question = input("\nFrage (Enter zum Beenden): ").strip()
        if not question:
            break
        print("\n--- OHNE RAG ---")
        print(answer_without_rag(question))

        answer, hits = answer_with_rag(question)
        print("\n--- MIT RAG ---")
        print(answer)
        print("\nGefundene Quellen:")
        for n, h in enumerate(hits, 1):
            print(f"  [{n}] {h['source']}, S. {h['page']} (gefunden mit: {h['method']})")
