from collections import Counter
from pathlib import Path
import re

from pypdf import PdfReader

DATA_DIR = Path("data")
CHUNK_SIZE = 800   # Zeichen pro Abschnitt
OVERLAP = 150      # Überlappung zwischen zwei Abschnitten

# Kopf-/Fußzeilen der beiden HSD-Dokumente, die auf jeder Seite wiederholt werden
HEADER_PATTERN = re.compile(
    r"HS Düsseldorf, FB Medien Modulhandbuch B\. Sc\. DAISY Seite \d+ von \d+"
    r"|S\. \d+ / \d+ HSD"
)


def remove_repeated_lines(page_texts, edge_lines=3, min_share=0.5):
    """Entfernt Kopf-/Fußzeilen aus beliebigen PDFs.

    Eine Zeile gilt als Kopf-/Fußzeile, wenn sie unter den ersten oder letzten
    `edge_lines` Zeilen einer Seite steht und auf mindestens `min_share` aller
    Seiten vorkommt. Zahlen werden dabei ignoriert (z. B. "Seite 3 von 20").
    """
    if len(page_texts) < 3:
        return page_texts

    def norm(line):
        return re.sub(r"\d+", "#", line.strip())

    counts = Counter()
    for text in page_texts:
        lines = [l for l in text.splitlines() if l.strip()]
        edges = lines[:edge_lines] + lines[-edge_lines:]
        counts.update({norm(l) for l in edges})
    repeated = {l for l, c in counts.items() if c >= min_share * len(page_texts)}

    cleaned = []
    for text in page_texts:
        lines = [l for l in text.splitlines() if l.strip()]
        n = len(lines)
        keep = [
            l for j, l in enumerate(lines)
            if not ((j < edge_lines or j >= n - edge_lines) and norm(l) in repeated)
        ]
        cleaned.append("\n".join(keep))
    return cleaned


def load_pages(pdf_path, generic_cleaning=False):
    """Liest ein PDF Seite für Seite und merkt sich Dateiname und Seitenzahl."""
    reader = PdfReader(pdf_path)
    texts = [page.extract_text() or "" for page in reader.pages]
    if generic_cleaning:
        texts = remove_repeated_lines(texts)

    pages = []
    for i, text in enumerate(texts):
        text = " ".join(text.split())               # überflüssige Leerzeichen/Umbrüche entfernen
        text = HEADER_PATTERN.sub("", text).strip()
        pages.append({"source": Path(pdf_path).name, "page": i + 1, "text": text})
    return pages


def split_into_chunks(pages, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Zerlegt jede Seite in überlappende Abschnitte fester Länge."""
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            chunks.append({
                "source": p["source"],
                "page": p["page"],
                "text": text[start:start + chunk_size],
            })
            start += chunk_size - overlap
    return chunks


def load_all_chunks(data_dir=DATA_DIR, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Liest alle PDFs im data-Ordner ein und gibt alle Abschnitte zurück."""
    pages = []
    for pdf in sorted(Path(data_dir).glob("*.pdf")):
        pages += load_pages(pdf)
    return split_into_chunks(pages, chunk_size, overlap)


if __name__ == "__main__":
    chunks = load_all_chunks()
    if not chunks:
        raise SystemExit("Keine PDFs im Ordner 'data' gefunden.")
    print(f"{len(chunks)} Abschnitte erzeugt\n")
    print("Beispiel-Abschnitt:")
    print(chunks[0])
