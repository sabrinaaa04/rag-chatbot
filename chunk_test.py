"""Vergleicht Abschnittsgrößen: Wie oft findet die Suche die richtige Seite?

Es wird nur die Suche gemessen (Hit@k), kein Sprachmodell gefragt.
Die Überlappung ist immer knapp 19 % der Abschnittsgröße, wie bei 800/150.

Zwei Vergleiche:
- gleiche Anzahl:    jede Größe liefert 6 Abschnitte (große liefern also mehr Text)
- gleiche Textmenge: jede Größe liefert zusammen etwa 4800 Zeichen (fairer Vergleich)
"""
import csv

from ingest import load_all_chunks
from rag import TOP_K, make_store, search

VARIANTS = [(400, 75), (800, 150), (1200, 225)]  # (Abschnittsgröße, Überlappung)
TEXT_BUDGET = 4800                               # Zeichen, entspricht 6 x 800
OUTFILE = "chunk_test.csv"


def is_hit(question, k, store):
    """Ist die richtige Seite unter den k gefundenen Abschnitten?"""
    hits = search(question["frage"], k=k, store=store)
    return any(
        h["source"] == question["quelle"] and str(h["page"]) == question["seite"]
        for h in hits
    )


if __name__ == "__main__":
    with open("testfragen.csv", encoding="utf-8") as f:
        # Fangfragen haben keine richtige Seite und werden ausgelassen
        questions = [q for q in csv.DictReader(f) if q["quelle"]]

    rows = []
    for size, overlap in VARIANTS:
        print(f"\nAbschnittsgröße {size}, Überlappung {overlap}")
        chunks = load_all_chunks(chunk_size=size, overlap=overlap)
        store = make_store(chunks)  # berechnet die Embeddings neu
        for comparison, k in (("gleiche Anzahl", TOP_K), ("gleiche Textmenge", TEXT_BUDGET // size)):
            missed = [q["id"] for q in questions if not is_hit(q, k, store)]
            rows.append({
                "vergleich": comparison,
                "groesse": size,
                "ueberlappung": overlap,
                "abschnitte": len(chunks),
                "k": k,
                "treffer": len(questions) - len(missed),
                "fragen": len(questions),
                "nicht_gefunden": " ".join(missed),
            })

    with open(OUTFILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'Vergleich':<20}{'Größe':>6}{'Abschnitte':>12}{'k':>4}{'Treffer':>10}   nicht gefunden")
    for r in sorted(rows, key=lambda r: r["vergleich"]):
        hits = f"{r['treffer']}/{r['fragen']}"
        print(f"{r['vergleich']:<20}{r['groesse']:>6}{r['abschnitte']:>12}{r['k']:>4}{hits:>10}   {r['nicht_gefunden']}")
    print(f"\nGespeichert in {OUTFILE}")
