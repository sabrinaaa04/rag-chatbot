# Frag die Prüfungsordnung: ein RAG-Chatbot gegen Halluzinationen

Ein Chatbot, der Fragen zu Dokumenten beantwortet, die ein Sprachmodell beim Training nie gesehen hat,
am Beispiel der Prüfungsordnung und des Modulhandbuchs des Studiengangs DAISY (Hochschule Düsseldorf).
Das System läuft vollständig lokal und offline.

Projekt im Modul *Advances in Intelligent Systems* (WiSe 2026/27, Prof. Dr. Dennis Müller), Hochschule Düsseldorf.

## Motivation

Sprachmodelle klingen auch dann überzeugend, wenn sie sich Antworten ausdenken (Halluzinationen).
Bei Regelwerken wie einer Prüfungsordnung kann das echte Folgen haben, z. B. bei einer falsch verstandenen Frist.
**Retrieval Augmented Generation (RAG)** soll das verhindern: Das System sucht zuerst passende Textstellen
in den Dokumenten und lässt das Sprachmodell nur auf dieser Grundlage antworten – mit Quellenangabe.

**Forschungsfrage:** Beantwortet ein Sprachmodell Fragen zu unbekannten Dokumenten mit RAG besser als ohne RAG?

## Funktionsweise

```
PDFs ─► Text pro Seite ─► Abschnitte (800 Zeichen, 150 Überlappung)
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
          Embeddings (bge-m3)              Stichwortindex (BM25)
          + FAISS-Vektorindex
                    └──────────────┬──────────────┘
                                   ▼
Frage ─► Hybrid-Suche (abwechselnd Treffer aus beiden Listen, Top 6)
                                   ▼
          Sprachmodell (Qwen 3.5 4B oder Llama 3.2 3B) ─► Antwort + Quellenangabe
```

- **Lokal mit Ollama:** kostenlos, offline lauffähig, Dokumente verlassen den Rechner nicht.
- **bge-m3** als mehrsprachiges Embedding-Modell, weil die Dokumente deutsch sind.
- **Hybrid-Suche:** Die reine Vektorsuche scheitert, wenn Frage und Dokument unterschiedliche Wörter
  verwenden (z. B. „DAISY“ vs. „der unter § 1 aufgeführte Studiengang“). BM25 findet exakte Begriffe.
- **Strenger Prompt:** Das Modell soll ablehnen, wenn die Antwort nicht in den Abschnitten steht –
  bei Regelwerken ist keine Antwort besser als eine falsche.

## Ergebnisse

Auswertung mit 33 Testfragen (28 beantwortbar, 5 Fangfragen), manuell bewertet
(siehe `bewertung.csv` für Llama und `bewertung_qwen.csv` für Qwen):

| 28 beantwortbare Fragen | richtig | falsch | abgelehnt |
|---|---|---|---|
| Llama 3.2 (3B) ohne RAG | 0 | 17 | 11 |
| Llama 3.2 (3B) mit RAG | 21 | 2 | 5 |
| Qwen 3.5 (4B) ohne RAG | 3 | 24 | 1 |
| Qwen 3.5 (4B) mit RAG | **25** | **1** | **2** |

- Fangfragen: mit RAG lehnen beide Modelle alle 5 korrekt ab. Ohne RAG lehnt Llama 2 ab, Qwen nur 1.
- Die Suche findet in 26 von 28 Fällen die richtige Seite (Hit@6 = 93 %).
- Bei Llama sind 6 von 7 Fehlern **Generierungsfehler**: Die richtige Stelle wurde gefunden,
  aber nicht genutzt. Qwen löst alle 6 davon, macht aber 2 neue Fehler.
- **Abschnittsgröße** (nur Suche, gleiche Textmenge): 400 Zeichen 28/28, 800 Zeichen 26/28, 1200 Zeichen 24/28
  richtige Seiten. Bei 28 Fragen ist das nur ein Hinweis.

## Installation

Getestet auf macOS (Apple M1, 8 GB RAM) mit Python 3.11.

1. **Ollama** installieren: https://ollama.com und die Modelle laden:
   ```bash
   ollama pull llama3.2:3b
   ollama pull qwen3.5:4b
   ollama pull bge-m3
   ```
2. **Repository klonen und Umgebung einrichten:**
   ```bash
   git clone https://github.com/sabrinaaa04/rag-chatbot.git
   cd rag-chatbot
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Index bauen** (liest alle PDFs im Ordner `data/`):
   ```bash
   python build_index.py
   ```

## Nutzung

| Befehl | Was passiert |
|---|---|
| `python app.py` | Startet die Weboberfläche unter http://127.0.0.1:7860 (Antworten ohne/mit RAG nebeneinander) |
| `LLM_MODEL=qwen3.5:4b python app.py` | Weboberfläche mit Qwen statt Llama (Standard ist Llama) |
| `python rag.py` | Chatbot im Terminal |
| `python evaluate.py` | Stellt alle Fragen aus `testfragen.csv` und speichert die Antworten in `ergebnisse.csv` |
| `LLM_MODEL=qwen3.5:4b python evaluate.py ergebnisse_qwen.csv` | Auswertung mit Qwen in eigener Datei |
| `python chunk_test.py` | Vergleicht Abschnittsgrößen (nur Suche) |

Eigene Dokumente: PDFs in den Ordner `data/` legen und `python build_index.py` erneut ausführen.

## Projektstruktur

```
├── data/              # Dokumente (Prüfungsordnung, Modulhandbuch)
├── ingest.py          # PDFs einlesen, Kopfzeilen entfernen, in Abschnitte zerlegen
├── build_index.py     # Embeddings berechnen, FAISS-Index speichern
├── rag.py             # Hybrid-Suche + Antwort ohne/mit RAG
├── app.py             # Weboberfläche (Gradio)
├── evaluate.py        # automatische Auswertung
├── chunk_test.py      # Vergleich der Abschnittsgrößen
├── testfragen.csv     # 33 Testfragen mit richtiger Antwort und Fundstelle
├── bewertung.csv      # Antworten + manuelle Bewertung (Llama)
├── bewertung_qwen.csv # Antworten + manuelle Bewertung (Qwen)
└── notizen.md         # Projekttagebuch: Entscheidungen und Beobachtungen
```

## Grenzen

- Kleine Modelle (3B und 4B): ziehen Schlussfolgerungen nicht immer sicher und verwechseln ähnliche Regeln oder Module.
- Quellenangaben des Modells sind teilweise falsch.
- Tabellen (z. B. im Modulhandbuch) verlieren beim Auslesen ihre Struktur.
- Das System kennt nur die Dokumente im Ordner `data/` – sind sie veraltet, sind es auch die Antworten.
- Kleine Testmenge (33 Fragen), manuell von einer Person bewertet.
  Bei Qwen hat Claude Bewertungen vorgeschlagen, die von Hand geprüft wurden.

## Quellen

- P. Lewis et al.: *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020.
- Y. Gao et al.: *Retrieval-Augmented Generation for Large Language Models: A Survey*, arXiv 2023.
- M. Douze et al.: *The Faiss library*, arXiv 2024.
- G. V. Cormack et al.: *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009.

Bei der Entwicklung wurde Claude (Anthropic) als Programmier- und Schreibassistenz genutzt.

## Lizenz

MIT – siehe [LICENSE](LICENSE).
