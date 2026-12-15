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
          Sprachmodell (Llama 3.2, 3B) ─► Antwort + Quellenangabe
```

- **Lokal mit Ollama:** kostenlos, offline lauffähig, Dokumente verlassen den Rechner nicht.
- **bge-m3** als mehrsprachiges Embedding-Modell, weil die Dokumente deutsch sind.
- **Hybrid-Suche:** Die reine Vektorsuche scheitert, wenn Frage und Dokument unterschiedliche Wörter
  verwenden (z. B. „DAISY“ vs. „der unter § 1 aufgeführte Studiengang“). BM25 findet exakte Begriffe.
- **Strenger Prompt:** Das Modell soll ablehnen, wenn die Antwort nicht in den Abschnitten steht –
  bei Regelwerken ist keine Antwort besser als eine falsche.

## Ergebnisse

Auswertung mit 33 Testfragen (28 beantwortbar, 5 Fangfragen), manuell bewertet (siehe `bewertung.csv`):

| 28 beantwortbare Fragen | richtig | falsch (halluziniert) | abgelehnt |
|---|---|---|---|
| ohne RAG | 0 | 17 | 11 |
| mit RAG | **21** | **2** | 5 |

- Fangfragen: mit RAG alle 5 korrekt abgelehnt, ohne RAG 3 halluziniert.
- Die Suche findet in 26 von 28 Fällen die richtige Seite (Hit@6 = 93 %).
- 6 von 7 Fehlern mit RAG sind **Generierungsfehler**: Die richtige Stelle wurde gefunden,
  das kleine Sprachmodell hat sie aber nicht genutzt.

## Installation

Getestet auf macOS (Apple M1, 8 GB RAM) mit Python 3.11.

1. **Ollama** installieren: https://ollama.com und die Modelle laden:
   ```bash
   ollama pull llama3.2:3b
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
| `python rag.py` | Chatbot im Terminal |
| `python evaluate.py` | Stellt alle Fragen aus `testfragen.csv` und speichert die Antworten in `ergebnisse.csv` |

Eigene Dokumente: PDFs in den Ordner `data/` legen und `python build_index.py` erneut ausführen.

## Projektstruktur

```
├── data/              # Dokumente (Prüfungsordnung, Modulhandbuch)
├── ingest.py          # PDFs einlesen, Kopfzeilen entfernen, in Abschnitte zerlegen
├── build_index.py     # Embeddings berechnen, FAISS-Index speichern
├── rag.py             # Hybrid-Suche + Antwort ohne/mit RAG
├── app.py             # Weboberfläche (Gradio)
├── evaluate.py        # automatische Auswertung
├── testfragen.csv     # 33 Testfragen mit richtiger Antwort und Fundstelle
├── bewertung.csv      # Antworten + manuelle Bewertung
└── notizen.md         # Projekttagebuch: Entscheidungen und Beobachtungen
```

## Grenzen

- Kleines Modell (3B): zieht einfache Schlussfolgerungen nicht sicher und verwechselt ähnliche Regeln.
- Quellenangaben des Modells sind teilweise falsch.
- Tabellen (z. B. im Modulhandbuch) verlieren beim Auslesen ihre Struktur.
- Das System kennt nur die Dokumente im Ordner `data/` – sind sie veraltet, sind es auch die Antworten.
- Kleine Testmenge (33 Fragen), manuell von einer Person bewertet.

## Quellen

- P. Lewis et al.: *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020.
- Y. Gao et al.: *Retrieval-Augmented Generation for Large Language Models: A Survey*, arXiv 2023.
- M. Douze et al.: *The Faiss library*, arXiv 2024.
- G. V. Cormack et al.: *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009.

Bei der Entwicklung wurde Claude (Anthropic) als Programmier- und Schreibassistenz genutzt.

## Lizenz

MIT – siehe [LICENSE](LICENSE).
