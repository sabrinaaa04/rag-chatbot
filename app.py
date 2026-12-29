import re

import gradio as gr

from design import AVATAR, CHAT_PLACEHOLDER, CSS, HEADER_HTML, THEME
from ingest import load_pages, split_into_chunks
from rag import (
    HISTORY_TURNS,
    LLM_MODEL,
    MODELS,
    answer_with_rag,
    answer_without_rag,
    chat_answer_stream,
    make_store,
)

DEFAULT_INFO = "Durchsucht werden: **Prüfungsordnung** und **Modulhandbuch** des Studiengangs DAISY."
SOURCE_MARK = "\n\n<small>"  # trennt im Chat die Antwort von der Quellenzeile

# Startmodell: das per LLM_MODEL gewählte, falls es in der Auswahl steht, sonst Qwen
START_MODEL = next((name for name, m in MODELS.items() if m == LLM_MODEL), list(MODELS)[0])


# ---------- Hilfsfunktionen ----------

def model_note(label):
    """Kurzer Hinweis unter der Modellauswahl."""
    if MODELS[label].startswith("claude"):
        return ("☁️ Läuft über die Anthropic-API und braucht Internet. "
                "Fragen und gefundene Textstellen werden an Anthropic gesendet.")
    return "💻 Läuft lokal auf diesem Rechner, ohne Internet."


def ask_safely(func, *args, **kwargs):
    """Fängt Fehler ab (z. B. kein Internet bei Claude), damit die Oberfläche nicht abstürzt."""
    try:
        return func(*args, **kwargs), None
    except Exception as error:  # noqa: BLE001
        return None, f"⚠️ Das Sprachmodell ist gerade nicht erreichbar ({type(error).__name__}). " \
                     "Bei Claude: Internet und API-Schlüssel prüfen oder auf Qwen wechseln."


def cited_numbers(hits, answer=None):
    """Nummern der Abschnitte; mit answer nur die, die das Modell zitiert hat."""
    numbers = range(1, len(hits) + 1)
    if answer is not None:
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(hits)]
        numbers = sorted(set(cited))
    return numbers


def sources_detail(hits):
    """Alle gefundenen Textstellen ausführlich (für Vergleich und Chat-Details)."""
    return "\n\n".join(
        f"**[{n}] {h['source']}, S. {h['page']}** (gefunden mit: {h['method']})\n\n> {h['text'][:300]} …"
        for n, h in enumerate(hits, 1)
    )


# ---------- Eigenes Dokument ----------

def load_document(file):
    """Baut aus einem hochgeladenen PDF einen eigenen Index für die Suche."""
    if file is None:
        return None, DEFAULT_INFO
    pages = load_pages(file, generic_cleaning=True)
    chunks = split_into_chunks(pages)
    if not chunks:
        return None, "In dieser PDF wurde kein Text gefunden (z. B. ein eingescanntes Dokument). " + DEFAULT_INFO
    store = make_store(chunks)
    name = pages[0]["source"]
    return store, f"Durchsucht wird jetzt: **{name}** ({len(pages)} Seiten, {len(chunks)} Abschnitte)."


def reset_document():
    return None, DEFAULT_INFO, None


# ---------- Chat ----------

NO_RAG_MARK = "⚠️ ohne Dokumente, nur das Sprachmodell"


def plain_text(content):
    """Gradio liefert Nachrichten teils als Liste wie [{'type': 'text', 'text': ...}]."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, (list, tuple)):
        return "".join(plain_text(part) for part in content)
    return str(content)


def recent_history(history):
    """Die letzten Fragen und Antworten für das Modell, ohne Quellenzeilen.

    Frage-Antwort-Paare ohne Dokumente (RAG aus) und Fehlermeldungen werden weggelassen,
    damit eine erfundene Antwort nicht als Zusammenhang weitergegeben wird.
    """
    pairs = []
    for question, answer in zip(history[::2], history[1::2]):
        text = plain_text(answer["content"])
        if NO_RAG_MARK in text or text.startswith("⚠️"):
            continue
        pairs.append([{"role": "user", "content": plain_text(question["content"])},
                      {"role": "assistant", "content": text.split(SOURCE_MARK)[0]}])
    return [msg for pair in pairs[-HISTORY_TURNS:] for msg in pair]


def with_sources(answer, hits):
    """Hängt an eine fertige Antwort die zitierten Quellen an."""
    if "nicht beantworten" in answer:
        # Bei einer Ablehnung keine Quellen: auch selbst geschriebene [1], [2] … entfernen
        return re.sub(r"\s*\[\d+\](\s*,\s*\[\d+\])*", "", answer).strip()
    cited = cited_numbers(hits, answer)
    if hits and cited:
        pages = sorted({f"{hits[n - 1]['source']}, S. {hits[n - 1]['page']}" for n in cited})
        return f"{answer}{SOURCE_MARK}📄 Quelle: {' · '.join(pages)}</small>"
    return answer


def respond(message, history, store, model_label, use_rag):
    """Zeigt die Frage sofort an und beantwortet sie. Die Antwort erscheint Stück für Stück."""
    message = message.strip()
    if not message:
        yield history, "", gr.update()
        return
    previous = recent_history(history)
    model = MODELS[model_label]
    history = history + [{"role": "user", "content": message}]
    thinking = "🦉 *Die Eule sucht …*" if use_rag else "🦉 *Die Eule denkt nach …*"
    yield history + [{"role": "assistant", "content": thinking}], "", gr.update()

    try:
        if use_rag:
            answer, hits, query = "", [], None
            for answer, hits, query in chat_answer_stream(message, previous, store=store, model=model):
                yield history + [{"role": "assistant", "content": answer or thinking}], "", gr.update()
            reply = with_sources(answer, hits)
            if query:
                details = f"🔎 Gesucht wurde nach: *{query}*\n\n" + sources_detail(hits)
            else:
                details = "*Keine Sachfrage erkannt, deshalb wurde nicht gesucht.*"
        else:
            answer = answer_without_rag(message, model=model, history=previous)
            reply = f"{answer}{SOURCE_MARK}{NO_RAG_MARK}</small>"
            details = "*Für diese Antwort wurden keine Dokumente durchsucht.*"
    except Exception as error:  # noqa: BLE001
        reply = (f"⚠️ Das Sprachmodell ist gerade nicht erreichbar ({type(error).__name__}). "
                 "Bei Claude: Internet und API-Schlüssel prüfen oder auf Qwen wechseln.")
        details = ""
    yield history + [{"role": "assistant", "content": reply}], "", details


def new_chat():
    return [], "", ""


# ---------- Vergleich ----------

def compare(question, store, model_label):
    """Beantwortet eine Frage ohne und mit RAG und gibt beide Antworten + Quellen zurück."""
    if not question.strip():
        return "", "", ""
    model = MODELS[model_label]
    without, error = ask_safely(answer_without_rag, question, model=model)
    if error:
        return error, error, ""
    result, error = ask_safely(answer_with_rag, question, store=store, model=model)
    if error:
        return without, error, ""
    with_rag, hits = result
    return without, with_rag, sources_detail(hits)


# ---------- Oberfläche ----------

with gr.Blocks(title="RAG-Chatbot DAISY") as demo:
    store = gr.State(None)  # None = Standard-Dokumente

    gr.HTML(HEADER_HTML)
    with gr.Row(elem_classes="card"):
        model_choice = gr.Dropdown(list(MODELS), value=START_MODEL, label="Sprachmodell", scale=1)
        with gr.Column(scale=2):
            note = gr.Markdown(model_note(START_MODEL))
            info = gr.Markdown(DEFAULT_INFO)

    with gr.Tabs():
        with gr.Tab("💬 Chat"):
            chatbot = gr.Chatbot(height=520, show_label=False, elem_id="chat",
                                 avatar_images=(None, AVATAR), placeholder=CHAT_PLACEHOLDER)
            with gr.Row():
                message = gr.Textbox(placeholder="Stellen Sie eine Frage zu Prüfungsordnung oder Modulhandbuch …",
                                     show_label=False, scale=8)
                send = gr.Button("Senden", variant="primary", scale=1)
            with gr.Row():
                use_rag = gr.Checkbox(value=True, label="Mit Dokumenten antworten (RAG)")
                clear = gr.Button("Neuer Chat", size="sm")
            with gr.Accordion("Gefundene Textstellen zur letzten Antwort", open=False):
                chat_sources = gr.Markdown()
            gr.Examples(
                examples=[
                    "Ab wie vielen Notenpunkten ist ein Modul bestanden?",
                    "Wie oft darf ich eine nicht bestandene Modulprüfung wiederholen?",
                    "Wie lang ist die Regelstudienzeit im Studiengang DAISY?",
                    "Was kostet ein Mittagessen in der Mensa?",
                ],
                inputs=message,
                label="Beispielfragen",
            )

        with gr.Tab("⚖️ Vergleich ohne / mit RAG"):
            gr.Markdown("Gleiche Frage, zwei Antworten: Was sagt das Sprachmodell **allein**, "
                        "und was sagt es **mit** Zugriff auf die Dokumente?")
            question = gr.Textbox(label="Ihre Frage", placeholder="z. B. Wie lang ist die Regelstudienzeit?")
            compare_button = gr.Button("Vergleichen", variant="primary")
            with gr.Row():
                # Markdown statt Textbox, damit Fettdruck und Listen der Modelle richtig angezeigt werden
                with gr.Column():
                    gr.Markdown("### Ohne RAG (nur Sprachmodell)")
                    out_without = gr.Markdown(container=True, min_height=160, line_breaks=True,
                                              elem_classes="box-ohne")
                with gr.Column():
                    gr.Markdown("### Mit RAG (Antwort aus den Dokumenten)")
                    out_with = gr.Markdown(container=True, min_height=160, line_breaks=True,
                                           elem_classes="box-mit")
            gr.Markdown("### Gefundene Textstellen")
            out_sources = gr.Markdown()
            gr.Examples(
                examples=[
                    "Ab wie vielen Notenpunkten ist ein Modul bestanden?",
                    "Wie viele Credit Points hat das Modul Advances in Intelligent Systems?",
                    "Wie lang ist die Regelstudienzeit im Studiengang DAISY?",
                    "Was kostet ein Mittagessen in der Mensa?",
                ],
                inputs=question,
                label="Beispielfragen",
            )

        with gr.Tab("📄 Eigenes Dokument"):
            gr.Markdown("Laden Sie ein eigenes PDF hoch, zum Beispiel ein Vorlesungsskript. "
                        "Danach antworten Chat und Vergleich **nur noch aus diesem Dokument**.")
            doc_file = gr.File(label="PDF hochladen", file_types=[".pdf"], type="filepath")
            reset = gr.Button("Zurück zu den Standard-Dokumenten", size="sm")
            gr.Markdown("<small>Das Einlesen dauert je nach Länge etwas. Eingescannte PDFs ohne Text, "
                        "Tabellen und Formeln werden nicht zuverlässig erkannt.</small>")

    model_choice.change(model_note, inputs=model_choice, outputs=note)

    # Die Frage erscheint sofort, die Antwort danach Stück für Stück
    for trigger in (send.click, message.submit):
        trigger(respond, inputs=[message, chatbot, store, model_choice, use_rag],
                outputs=[chatbot, message, chat_sources], show_progress="hidden")
    clear.click(new_chat, outputs=[chatbot, message, chat_sources])

    compare_inputs = [question, store, model_choice]
    compare_outputs = [out_without, out_with, out_sources]
    compare_button.click(compare, inputs=compare_inputs, outputs=compare_outputs)
    question.submit(compare, inputs=compare_inputs, outputs=compare_outputs)

    doc_file.upload(load_document, inputs=doc_file, outputs=[store, info])
    doc_file.clear(lambda: (None, DEFAULT_INFO), outputs=[store, info])
    reset.click(reset_document, outputs=[store, info, doc_file])

demo.launch(theme=THEME, css=CSS)
