import json
import os
import re

import faiss
import numpy as np
import ollama
from rank_bm25 import BM25Okapi

from build_index import CHUNKS_PATH, EMBED_MODEL, INDEX_PATH, embed

# Modell beim Start wählbar, z. B.: LLM_MODEL=qwen3.5:4b python app.py
# Modelle, deren Name mit "claude" beginnt, laufen über die Anthropic-API (Cloud),
# alle anderen lokal über Ollama.
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:3b")

# Auswahl in der Weboberfläche: Anzeigename -> Modellname
MODELS = {
    "Qwen 3.5 4B (lokal, offline)": "qwen3.5:4b",
    "Claude Sonnet 5.6 (Cloud)": "claude-sonnet-5-6",
}

REFUSAL = "Das kann ich anhand der Dokumente nicht beantworten."
HISTORY_TURNS = 2  # so viele frühere Fragen und Antworten bekommt das Modell im Chat mit
KEEP_ALIVE = "30m"  # so lange bleibt ein lokales Modell nach der letzten Frage im Speicher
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


def ask_claude(messages, model, system=None):
    """Schickt die Nachrichten an Claude (Anthropic-API).

    Der API-Schlüssel kommt aus der Umgebungsvariablen ANTHROPIC_API_KEY.
    Neuere Claude-Modelle denken immer kurz nach. effort "low" hält das kurz,
    damit Antworten schnell und günstig bleiben. temperature wird bei diesen
    Modellen nicht gesetzt, die Antworten können daher leicht schwanken.
    """
    import anthropic  # erst hier laden, damit die App auch ohne das Paket läuft

    extra = {"system": system} if system else {}
    response = anthropic.Anthropic().messages.create(
        model=model,
        max_tokens=2000,
        messages=messages,
        output_config={"effort": "low"},
        **extra,
    )
    # Die Antwort besteht aus mehreren Teilen (z. B. Denkschritt + Text): nur den Text nehmen
    return "".join(block.text for block in response.content if block.type == "text").strip()


def ask_llm(prompt, model=None, history=None, system=None):
    """Schickt einen Prompt an das gewählte Sprachmodell.

    history: frühere Chat-Nachrichten [{"role": "user"/"assistant", "content": ...}]
    system: optionale Grundanweisung (z. B. die Rolle des Chatbots)
    """
    model = model or LLM_MODEL
    messages = list(history or []) + [{"role": "user", "content": prompt}]
    if model.startswith("claude"):
        return ask_claude(messages, model, system)
    if system:
        messages = [{"role": "system", "content": system}] + messages

    extra = {}
    if model.startswith("qwen3"):
        extra["think"] = False  # Qwen 3.x: Denkprozess abschalten, nur die Antwort ausgeben
    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": 0},  # möglichst gleiche Antworten bei gleicher Frage
        keep_alive=KEEP_ALIVE,
        **extra,
    )
    return response["message"]["content"]


def stream_llm(prompt, model=None, history=None, system=None):
    """Wie ask_llm, gibt die Antwort aber Stück für Stück zurück (für den Chat).

    Lokale Modelle schreiben Wort für Wort, Claude liefert die Antwort am Stück.
    """
    model = model or LLM_MODEL
    if model.startswith("claude"):
        yield ask_llm(prompt, model=model, history=history, system=system)
        return
    messages = list(history or []) + [{"role": "user", "content": prompt}]
    if system:
        messages = [{"role": "system", "content": system}] + messages
    extra = {"think": False} if model.startswith("qwen3") else {}
    for part in ollama.chat(model=model, messages=messages, options={"temperature": 0},
                            keep_alive=KEEP_ALIVE, stream=True, **extra):
        yield part["message"]["content"]


def answer_without_rag(question, model=None, history=None):
    return ask_llm(question, model=model, history=history)


def answer_with_rag(question, store=None, model=None, history=None, search_query=None):
    """Sucht passende Abschnitte und lässt das Modell nur damit antworten.

    search_query: Text für die Suche, falls er von der Frage abweicht
    (im Chat wird bei Nachfragen die vorige Frage mitgesucht).
    """
    hits = search(search_query or question, store=store)
    context = "\n\n".join(
        f"[{n}] ({h['source']}, S. {h['page']}): {h['text']}" for n, h in enumerate(hits, 1)
    )
    prompt = f"""Beantworte die Frage ausschließlich mit Hilfe der folgenden Textabschnitte.
Nenne am Ende die Nummern der Abschnitte, die du verwendet hast, z. B. [1].
Wenn die Antwort nicht in den Abschnitten steht, antworte genau mit:
"{REFUSAL}"

Textabschnitte:
{context}

Frage: {question}
Antwort:"""
    return ask_llm(prompt, model=model, history=history), hits


# ---------- Chat: Gespräch mit Nachfragen und Smalltalk ----------

CHAT_SYSTEM = f"""Du bist ein freundlicher Chatbot, der Fragen zu Dokumenten beantwortet.
Welche Dokumente gerade durchsucht werden, kann sich ändern (z. B. ein hochgeladenes PDF).
Regeln:
- Bei Begrüßung, Dank oder Smalltalk antwortest du kurz und freundlich und bietest deine Hilfe an.
  Sprich dabei allgemein von „den Dokumenten“ und nenne keine Dokumentnamen, Regeln oder Zahlen.
- Sachfragen beantwortest du ausschließlich mit den Textabschnitten, die mit der Nachricht kommen.
  Nenne am Ende die Nummern der verwendeten Abschnitte, z. B. [1].
- Steht die Antwort nicht in den Abschnitten, antworte genau mit: "{REFUSAL}"
- Antworte auf Deutsch, kurz und nur auf die letzte Nachricht. Bei Nachfragen beachtest du den Verlauf."""

NO_SEARCH = "KEINE"


def rewrite_question(message, history, model=None):
    """Macht aus einer Chat-Nachricht eine eigenständige Suchfrage.

    Beispiel: "Und wie viele Credit Points sind das?" -> "Wie viele Credit Points hat das
    Bachelorstudium DAISY?". Bei Begrüßung, Dank oder Smalltalk wird None zurückgegeben,
    dann wird nicht gesucht.
    """
    verlauf = "\n".join(
        f"{'Nutzer' if m['role'] == 'user' else 'Chatbot'}: {m['content']}" for m in history
    ) or "(noch kein Verlauf)"
    prompt = f"""Hier sind ein Chatverlauf und eine neue Nachricht.
Wenn die neue Nachricht eine Sachfrage ist, formuliere sie als eigenständige Frage, die man auch
ohne den Verlauf versteht. Ersetze dabei Wörter wie „sie“, „das“ oder „dort“ durch das, worauf
sie sich beziehen. Gib nur die Frage aus.
Wenn die neue Nachricht keine Sachfrage ist (z. B. Begrüßung, Dank, Smalltalk), gib nur das Wort
{NO_SEARCH} aus.

Verlauf:
{verlauf}

Neue Nachricht: {message}
Ausgabe:"""
    output = ask_llm(prompt, model=model).strip().strip('"„“').splitlines()
    query = output[0].strip() if output else ""
    if not query or query.upper().startswith(NO_SEARCH):
        return None
    return query


SMALLTALK = re.compile(
    r"^(hallo|hi|hey|moin|servus|guten (morgen|tag|abend)|danke|vielen dank|dankeschön|"
    r"tschüss|ciao|bye|ok|okay|super|cool|alles klar|wie geht'?s)\b",
    re.IGNORECASE,
)
FOLLOWUP = re.compile(
    r"^(und|aber|auch|was ist mit|wie ist es mit|gilt das)\b|"
    r"\b(sie|ihn|ihr|es|das|dies\w*|dort|dafür|dazu|davon|damit|darüber|deren|dessen)\b",
    re.IGNORECASE,
)


def search_query_for(message, history, model=None):
    """Entscheidet ohne unnötige Modellaufrufe, wonach gesucht wird.

    - Begrüßung, Dank, Smalltalk (kurz): None, es wird nicht gesucht.
    - Nachfrage mit Bezug auf den Verlauf: das Modell formuliert sie um.
    - Sonst: die Nachricht selbst ist die Suchfrage.
    """
    words = message.split()
    if SMALLTALK.match(message.strip()) and len(words) <= 5:
        return None
    if history and len(words) <= 15 and FOLLOWUP.search(message):
        return rewrite_question(message, history, model=model)
    return message


def chat_answer_stream(message, history, store=None, model=None):
    """Wie chat_answer, aber die Antwort kommt Stück für Stück.

    Gibt nacheinander (bisherige Antwort, gefundene Abschnitte, Suchfrage) zurück.
    """
    query = search_query_for(message, history, model=model)
    hits = []
    if query is None:
        prompt = message
    else:
        hits = search(query, store=store)
        context = "\n\n".join(
            f"[{n}] ({h['source']}, S. {h['page']}): {h['text']}" for n, h in enumerate(hits, 1)
        )
        prompt = f"""Textabschnitte:
{context}

Nachricht: {message}
(Gemeint ist: {query})"""
    answer = ""
    for part in stream_llm(prompt, model=model, history=history, system=CHAT_SYSTEM):
        answer += part
        yield answer, hits, query


def chat_answer(message, history, store=None, model=None):
    """Antwortet im Chat: erst die Frage verstehen, dann suchen, dann antworten.

    Gibt (Antwort, gefundene Abschnitte, Suchfrage) zurück.
    Bei Smalltalk wird nicht gesucht (Abschnitte = [], Suchfrage = None).
    """
    query = rewrite_question(message, history, model=model)
    if query is None:
        return ask_llm(message, model=model, history=history, system=CHAT_SYSTEM), [], None

    hits = search(query, store=store)
    context = "\n\n".join(
        f"[{n}] ({h['source']}, S. {h['page']}): {h['text']}" for n, h in enumerate(hits, 1)
    )
    prompt = f"""Textabschnitte:
{context}

Nachricht: {message}
(Gemeint ist: {query})"""
    return ask_llm(prompt, model=model, history=history, system=CHAT_SYSTEM), hits, query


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
