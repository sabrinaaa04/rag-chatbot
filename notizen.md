# Projektnotizen RAG-Chatbot

## Entscheidungen
- LLM lokal über Ollama (llama3.2:3b): kostenlos, offline lauffähig für KI-Con, Daten bleiben lokal. Nachteil: kleines Modell, schwächer als z. B. GPT-4.
- Embedding-Modell bge-m3 statt nomic-embed-text, weil die Dokumente deutsch sind (bge-m3 ist mehrsprachig).
- FAISS IndexFlatIP mit normalisierten Vektoren = Kosinus-Ähnlichkeit, exakte Suche (bei ~700 Abschnitten schnell genug).
- Chunking: 800 Zeichen, 150 Überlappung, pro Seite (damit Quelle + Seitenzahl bekannt sind).
- temperature = 0, damit die Antworten für die Auswertung wiederholbar sind.
- Hybrid-Suche mit Interleaving (abwechselnd Treffer aus Vektorsuche und BM25), TOP_K = 6.
- Strenger Prompt: nur aus den Abschnitten antworten, sonst feste Ablehnungsformel.
- Sprachmodell und Suchmodus per Umgebungsvariable wählbar (LLM_MODEL, SEARCH_MODE), damit Varianten ohne Code-Änderung verglichen werden können.
- Weboberfläche mit Gradio: Antwort ohne/mit RAG nebeneinander + gefundene Textstellen; app.py ruft nur Funktionen aus rag.py auf (Oberfläche und Logik getrennt).

## Beobachtungen
- Ohne RAG: Modell sagt oft ehrlich „weiß ich nicht“, erfindet aber manchmal (z. B. Mensa-Preise).
  → Auswertung mit 3 Kategorien: richtig / falsch (halluziniert) / abgelehnt.
- Kopfzeilen im Modulhandbuch („… DAISY Seite X von 147“) haben die Suche verfälscht → per Regex entfernt.
- Frage „Regelstudienzeit im Studiengang DAISY“: falsche Seiten gefunden, weil die PO nie „DAISY“ schreibt.
  Ohne „DAISY“ in der Frage → richtige Antwort (7 Semester).
  → Schwäche reiner Vektorsuche bei unterschiedlicher Wortwahl → Hybrid-Suche (BM25 + Vektoren).
- Frage zur Wiederholung: richtige Seite (PO S. 12, § 17 Abs. 3) gefunden, Modell lehnt trotzdem ab.
  → Generierungsfehler, nicht Retrieval-Fehler.
- Hybrid-Suche zuerst mit Reciprocal Rank Fusion (RRF): hat nicht geholfen, weil RRF Treffer bevorzugt,
  die in beiden Listen vorkommen. § 6 wurde nur von BM25 gefunden und ging dadurch verloren.
  → Stattdessen abwechselnd Treffer aus beiden Listen nehmen (Interleaving), TOP_K = 6.
  → Ergebnis: „Regelstudienzeit im Studiengang DAISY“ jetzt richtig beantwortet (7 Semester, PO S. 4 über BM25).
- Quellenangabe des Modells teilweise falsch: Antwort richtig, aber es nennt auch eine Quelle,
  in der die Antwort nicht steht. → Limitation kleiner Modelle; in der Auswertung Antwort und Quelle getrennt bewerten.
- Wiederholungsfrage: Hybrid-Suche findet PO S. 12 (§ 17 Abs. 3: Wiederholbarkeit nicht eingeschränkt),
  Llama 3.2 lehnt mit strengem Prompt trotzdem ab → Generierungsfehler.
- Test mit lockerem Prompt (Schlussfolgerungen erlaubt): Modell antwortet FALSCH „nur einmal“,
  weil es die Kolloquiums-Regel (PO S. 11) auf alle Prüfungen überträgt. Keine Quellenangabe.
  → Zielkonflikt: lockerer Prompt = mehr Antworten, aber Halluzinationen; strenger Prompt = Ablehnung.
  → Entscheidung: strenger Prompt, weil bei Prüfungsordnungen keine Antwort besser ist als eine falsche.
- Lockerer Prompt: Regelstudienzeit richtig, Mensa richtig abgelehnt, aber Quellenangaben fehlen komplett.
- Bewusst keine testspezifischen Hinweise in den Prompt geschrieben (z. B. „nicht eingeschränkt = beliebig oft“),
  sonst wäre die Auswertung nicht fair.
- Regression: CP-Frage (Advances in IS) wurde anfangs richtig beantwortet, nach Kopfzeilen-Entfernung +
  Hybrid-Suche + TOP_K = 6 abgelehnt. Richtige Stelle (MHB S. 45) nur noch auf Platz 6/6.
  → Mehr Kontext = mehr Störtext für kleines Modell. → Systematische Auswertung nötig, um Varianten fair zu vergleichen.
- Größeres Modell: qwen2.5:3b ließ sich wegen instabilem Internet nicht laden; stattdessen qwen3.5:4b gewählt
  (passt zu 8 GB RAM), Download läuft.

## Auswertung
- Testset: 33 Fragen (19 Prüfungsordnung, 9 Modulhandbuch, 5 Fangfragen) mit richtiger Antwort und Fundstelle
  (testfragen.csv). Mit KI-Unterstützung erstellt, Antworten in den PDFs geprüft.
- evaluate.py stellt alle Fragen ohne und mit RAG, misst Hit@k (richtige Seite unter den gefundenen Abschnitten?)
  und erkennt Ablehnungen automatisch. Richtig/falsch wird manuell bewertet.
- Messfehler der automatischen Ablehnungserkennung: Sie erkennt nur die feste Formel „nicht beantworten“;
  ohne RAG lehnt das Modell mit eigenen Worten ab → automatisch 0 Ablehnungen, manuell 11.
- Ergebnisse (28 beantwortbare Fragen, Llama 3.2 3B):

  | Variante | richtig | falsch | abgelehnt | Hit@6 |
  |---|---|---|---|---|
  | ohne RAG | 0 | 17 | 11 | – |
  | RAG nur Vektorsuche | 18 | 1 | 9 | 25/28 |
  | RAG Hybrid-Suche | 21 | 2 | 5 | 26/28 |

- Fangfragen: mit RAG (beide Varianten) 5/5 korrekt abgelehnt; ohne RAG 3 halluziniert
  (z. B. „HSD = Hochschule für Sanitätsdienste“, erfundene Bedeutung von DAISY).
- Fehleranalyse Hybrid: 6 von 7 Fehlern sind Generierungsfehler (richtige Seite gefunden, Modell nutzt sie nicht),
  nur 1 Retrieval-Fehler. Nur Vektorsuche: 8 von 10 Generierungsfehler. → Engpass ist das Sprachmodell, nicht die Suche.
- Ablationsstudie (nur Vektor vs. Hybrid): Hybrid +3 richtige Antworten, Ablehnungen 9 → 5, aber 1 falsche Antwort mehr.
  Nicht bei jeder Frage besser (Vektor löst 2 Fragen, an denen Hybrid scheitert). Bei 28 Fragen nur ein Hinweis,
  kein sicherer Beweis.
- Hit@k unterschätzt manchmal: Frage 23 richtig beantwortet, obwohl die erwartete Seite fehlte
  (Info stand auch auf einer anderen Seite).

## Generalisierung / Grenzen
- Kopfzeilen-Regex war auf die zwei HSD-PDFs zugeschnitten (Überanpassung an Entwicklungsdaten).
  → Allgemeine Erkennung: Zeilen, die oben/unten auf ≥ 50 % der Seiten wiederkehren, werden entfernt.
  Getestet an PO, Modulhandbuch, Vorlesungsskript und Exposé: entfernt genau die Kopf-/Fußzeilen.
  Wird beim Upload genutzt; die Standard-Pipeline bleibt unverändert, damit die Auswertung vergleichbar bleibt.
- PDF-Upload in der Demo: Besucher können eigene Dokumente testen (Index wird beim Hochladen gebaut).
- Nicht unterstützt / schwierig: eingescannte PDFs (keine OCR), Tabellen, passwortgeschützte PDFs, andere Formate.
- Veraltete Dokumente: Für die PO gibt es eine Änderungssatzung (§ 17 Abs. 7) → System kennt nur, was in data/ liegt.
- Fremde PDFs nicht ins öffentliche Repo laden, nur verlinken.

## Offene Punkte
- Hybrid-Suche testen ✅ erledigt
- Generierungsfehler: besserer Prompt ✅ getestet (lockerer Prompt halluziniert → verworfen); anderes Modell → Qwen 3.5 (4B) testen
- Claude als Cloud-Modell zum Vergleich (Obergrenze)
- Generalisierungstest mit einer PO einer anderen Hochschule (nach dem Training des Modells veröffentlicht)
- Abschnitte an Paragrafen-Grenzen schneiden
