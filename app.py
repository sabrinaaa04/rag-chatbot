import gradio as gr

from ingest import load_pages, split_into_chunks
from rag import LLM_MODEL, answer_with_rag, answer_without_rag, make_store

DEFAULT_INFO = "Durchsucht werden: **Prüfungsordnung** und **Modulhandbuch** des Studiengangs DAISY."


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
    return None, DEFAULT_INFO


def compare(question, store):
    """Beantwortet eine Frage ohne und mit RAG und gibt beide Antworten + Quellen zurück."""
    if not question.strip():
        return "", "", ""
    without = answer_without_rag(question)
    with_rag, hits = answer_with_rag(question, store=store)
    sources = "\n\n".join(
        f"**[{n}] {h['source']}, S. {h['page']}** (gefunden mit: {h['method']})\n\n> {h['text'][:300]} …"
        for n, h in enumerate(hits, 1)
    )
    return without, with_rag, sources


with gr.Blocks(title="RAG-Chatbot DAISY") as demo:
    store = gr.State(None)  # None = Standard-Dokumente

    gr.Markdown(
        "# Frag die Prüfungsordnung\n"
        "Stellen Sie eine Frage und vergleichen Sie: Was antwortet ein Sprachmodell "
        "**ohne** und **mit** Zugriff auf die Dokumente?\n\n"
        f"Sprachmodell: `{LLM_MODEL}` · läuft lokal, ohne Internet"
    )
    info = gr.Markdown(DEFAULT_INFO)

    with gr.Accordion("Eigenes Dokument (PDF) ausprobieren", open=False):
        doc_file = gr.File(label="PDF hochladen", file_types=[".pdf"], type="filepath")
        gr.Markdown("Das Einlesen dauert je nach Länge etwas. Datei entfernen (×) = zurück zu den Standard-Dokumenten.")

    question = gr.Textbox(label="Ihre Frage", placeholder="z. B. Wie lang ist die Regelstudienzeit?")
    button = gr.Button("Fragen", variant="primary")

    with gr.Row():
        # Markdown statt Textbox, damit Fettdruck und Listen der Modelle richtig angezeigt werden
        with gr.Column():
            gr.Markdown("### Ohne RAG (nur Sprachmodell)")
            out_without = gr.Markdown(container=True, min_height=160, line_breaks=True)
        with gr.Column():
            gr.Markdown("### Mit RAG (Antwort aus den Dokumenten)")
            out_with = gr.Markdown(container=True, min_height=160, line_breaks=True)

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
    )

    doc_file.upload(load_document, inputs=doc_file, outputs=[store, info])
    doc_file.clear(reset_document, outputs=[store, info])
    button.click(compare, inputs=[question, store], outputs=[out_without, out_with, out_sources])
    question.submit(compare, inputs=[question, store], outputs=[out_without, out_with, out_sources])

demo.launch()
