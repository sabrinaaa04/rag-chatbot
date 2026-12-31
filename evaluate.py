import csv
import os
import sys
import time
from rag import answer_with_rag, answer_without_rag

TESTSET = "testfragen.csv"
OUTFILE = sys.argv[1] if len(sys.argv) > 1 else "ergebnisse.csv"


def is_refusal(answer):
    """Erkennt, ob das Modell die Antwort verweigert hat."""
    return "nicht beantworten" in answer.lower()


with open(TESTSET, encoding="utf-8") as f:
    questions = list(csv.DictReader(f))

results = []
if os.path.exists(OUTFILE):
    with open(OUTFILE, encoding="utf-8") as f:
        results = list(csv.DictReader(f))
done = {r["id"] for r in results}
start = time.time()

for q in questions:
    if q["id"] in done:
        continue
    print(f"[{q['id']}/{len(questions)}] {q['frage']}")
    without = answer_without_rag(q["frage"])
    with_rag, hits = answer_with_rag(q["frage"])

    # Hit@k: Wurde die richtige Seite unter den gefundenen Abschnitten gefunden?
    if q["quelle"]:
        found = any(h["source"] == q["quelle"] and str(h["page"]) == q["seite"] for h in hits)
        hit = "ja" if found else "nein"
    else:
        hit = "-"  # Fangfrage: es gibt keine richtige Seite

    results.append({
        "id": q["id"],
        "kategorie": q["kategorie"],
        "frage": q["frage"],
        "richtige_antwort": q["richtige_antwort"],
        "antwort_ohne_rag": without,
        "antwort_mit_rag": with_rag,
        "gefundene_seiten": " | ".join(f"{h['source']} S.{h['page']}" for h in hits),
        "richtige_seite_gefunden": hit,
        # Ablehnungen werden automatisch erkannt, den Rest bewertest du selbst:
        "bewertung_ohne_rag": "abgelehnt" if is_refusal(without) else "",
        "bewertung_mit_rag": "abgelehnt" if is_refusal(with_rag) else "",
    })

    with open(OUTFILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

# Kurze Zusammenfassung
answerable = [r for r in results if r["richtige_seite_gefunden"] != "-"]
hits = sum(r["richtige_seite_gefunden"] == "ja" for r in answerable)
print(f"\nFertig in {(time.time() - start) / 60:.1f} Minuten → {OUTFILE}")
print(f"Richtige Seite gefunden (Hit@k): {hits}/{len(answerable)}")
print(f"Ablehnungen ohne RAG: {sum(r['bewertung_ohne_rag'] == 'abgelehnt' for r in results)}")
print(f"Ablehnungen mit RAG:  {sum(r['bewertung_mit_rag'] == 'abgelehnt' for r in results)}")