import gradio as gr
from rag import answer_with_rag, answer_without_rag


def compare(question):
    """Beantwortet eine Frage ohne und mit RAG und gibt beide Antworten + Quellen zurück."""
    if not question.strip():
        return "", "", ""
    without = answer_without_rag(question)
    with_rag, hits = answer_with_rag(question)
    sources = "\n\n".join(
        f"**[{n}] {h['source']}, S. {h['page']}** (gefunden mit: {h['method']})\n\n> {h['text'][:300]} …"
        for n, h in enumerate(hits, 1)
    )
    return without, with_rag, sources


with gr.Blocks(title="RAG-Chatbot DAISY") as demo:
    gr.Markdown(
        "# Frag die Prüfungsordnung\n"
        "Stellen Sie eine Frage zur DAISY-Prüfungsordnung oder zum Modulhandbuch "
        "und vergleichen Sie: Was antwortet ein Sprachmodell **ohne** und **mit** Zugriff auf die Dokumente?"
    )
    question = gr.Textbox(label="Ihre Frage", placeholder="z. B. Wie lang ist die Regelstudienzeit?")
    button = gr.Button("Fragen", variant="primary")

    with gr.Row():
        out_without = gr.Textbox(label="Ohne RAG (nur Sprachmodell)", lines=12)
        out_with = gr.Textbox(label="Mit RAG (Antwort aus den Dokumenten)", lines=12)

    gr.Markdown("### Gefundene Textstellen")
    out_sources = gr.Markdown()

    gr.Examples(
        examples=[
            "Wie viele Credit Points hat das Modul Advances in Intelligent Systems?",
            "Wie lang ist die Regelstudienzeit im Studiengang DAISY?",
            "Was kostet ein Mittagessen in der Mensa?",
        ],
        inputs=question,
    )

    button.click(compare, inputs=question, outputs=[out_without, out_with, out_sources])
    question.submit(compare, inputs=question, outputs=[out_without, out_with, out_sources])

demo.launch()