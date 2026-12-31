# Projektnotizen RAG-Chatbot

## Entscheidungen
- LLM lokal über Ollama (llama3.2:3b): kostenlos, offline lauffähig für KI-Con, Daten bleiben lokal. Nachteil: kleines Modell, schwächer als z. B. GPT-4.
- Demo-Modell: qwen3.5:4b (läuft ebenfalls lokal), weil es mit RAG 25 statt 21 von 28 Fragen richtig beantwortet. Llama bleibt als Vergleich.
- Embedding-Modell bge-m3 statt nomic-embed-text, weil die Dokumente deutsch sind (bge-m3 ist mehrsprachig).
- FAISS IndexFlatIP mit normalisierten Vektoren = Kosinus-Ähnlichkeit, exakte Suche (bei ~700 Abschnitten schnell genug).
- Chunking: 800 Zeichen, 150 Überlappung, pro Seite (damit Quelle + Seitenzahl bekannt sind).
- temperature = 0, damit die Antworten für die Auswertung wiederholbar sind.
- Hybrid-Suche mit Interleaving (abwechselnd Treffer aus Vektorsuche und BM25), TOP_K = 6.
- Strenger Prompt: nur aus den Abschnitten antworten, sonst feste Ablehnungsformel.
- Sprachmodell und Suchmodus per Umgebungsvariable wählbar (LLM_MODEL, SEARCH_MODE), damit Varianten ohne Code-Änderung verglichen werden können.
- Weboberfläche mit Gradio: Antwort ohne/mit RAG nebeneinander + gefundene Textstellen; app.py ruft nur Funktionen aus rag.py auf (Oberfläche und Logik getrennt).
- Optional Claude Sonnet 5.6 über die Anthropic-API als großes Cloud-Modell (Obergrenze zum Vergleich).
  Qwen bleibt Standard, weil es offline läuft und die Daten lokal bleiben. Bei Claude werden Frage und
  gefundene Abschnitte an Anthropic gesendet (Hinweis in der Oberfläche). API-Schlüssel nur als
  Umgebungsvariable, nie im Repo.
- Echter Chat statt einzelner Fragen: Nachfragen werden mit den letzten 2 Fragen und Antworten zu einer
  vollständigen Suchfrage umformuliert. Begrüßungen und Dank lösen keine Suche aus. Antworten ohne RAG
  werden nicht als Verlauf weitergegeben, damit erfundene Inhalte nicht weiterwirken.
- Antworten erscheinen Wort für Wort (Streaming), die Umformulierung läuft nur bei echten Nachfragen
  → kürzere Wartezeit mit dem lokalen Modell.
- Oberfläche neu gestaltet (Farben, Eule als Maskottchen, 3 Schritte erklärt), damit sie auf der KI-CON
  für Studierende ansprechend und selbsterklärend ist.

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
  (passt zu 8 GB RAM) und vollständig ausgewertet (siehe Auswertung).

## Qwen 3.5 (4B) – erster Test
- Zwei Fragen, an denen Llama gescheitert ist, beantwortet Qwen richtig:
- Wiederholung Modulprüfung: „unendlich oft“ (PO S. 12: Wiederholbarkeit nicht eingeschränkt). Llama lehnte mit strengem Prompt ab, mit lockerem Prompt sagte es fälschlich „nur einmal“.
- Credit Points AIS: 5 CP (MHB S. 45). Ohne RAG erfindet Qwen „6 CP“.
- Kein Denkprozess sichtbar (think=False wirkt), Quellen werden im Satz zitiert.
- Ausnahmen (Externes Semester, Bachelorarbeit) erwähnt Qwen nicht.

## Chat-Tests Qwen vs. Claude (29.12., Stichproben, keine systematische Auswertung)
- „hallo“ wurde anfangs mit der Regelstudienzeit beantwortet, weil die vorige Frage mitgesucht wurde
  und der strenge Prompt griff → eigener Chat-Prompt + Umformulierung der Frage gelöst.
- „Wer ist für Advances in Intelligent Systems verantwortlich?“: im Chat beantworten beide richtig
  (Dennis Müller). In der Auswertung nannte Qwen einen falschen Namen → Ergebnis hängt vom Prompt ab.
- „Wie viele Credit Points habe ich nach drei Semestern?“: Claude richtig (90 CP = 3 × 30 CP).
  Qwen einmal falsch (180 CP, obwohl es selbst 30 CP pro Semester nennt), einmal abgelehnt.
  Gleiche Textstelle (PO S. 20) → Generierungsfehler. Kleines Modell scheitert am Verknüpfen/Rechnen,
  und seine Antworten sind bei schweren Fragen nicht stabil.
- „Wie viele Module gibt es?“: beide lehnen ab. Grenze von RAG, nicht des Modells: Mit 6 Abschnitten
  sieht das Modell nie das ganze Dokument.
- „How often can I retake a failed exam?“ (Englisch): Die Suche findet die allgemeine Regel (PO S. 12)
  nicht, nur Bachelorarbeit/Kolloquium. Qwen klingt vollständig, ist es aber nicht. Claude sagt ehrlich,
  dass für Modulprüfungen nichts in den Abschnitten steht.
  → Größeres Modell gibt eher zu, wenn die Abschnitte nur teilweise passen.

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
- Fehleranalyse Hybrid: alle 7 Fehler sind Generierungsfehler. Frage 28 zählte zuerst als Retrieval-Fehler,
  die Antwort stand aber im gefundenen Inhaltsverzeichnis. Nur Vektorsuche: 8 von 10 Generierungsfehler.
  → Engpass ist das Sprachmodell, nicht die Suche.
- Ablationsstudie (nur Vektor vs. Hybrid): Hybrid +3 richtige Antworten, Ablehnungen 9 → 5, aber 1 falsche Antwort mehr.
  Nicht bei jeder Frage besser (Vektor löst 2 Fragen, an denen Hybrid scheitert). Bei 28 Fragen nur ein Hinweis,
  kein sicherer Beweis.
- Hit@k unterschätzt manchmal: Frage 23 richtig beantwortet, obwohl die erwartete Seite fehlte
  (Info stand auch auf einer anderen Seite).
- Modellvergleich (28 beantwortbare Fragen, gleiche Hybrid-Suche, gleicher Prompt, bewertung_qwen.csv):

  | Variante | richtig | falsch | abgelehnt |
  |---|---|---|---|
  | Llama 3.2 (3B) ohne RAG | 0 | 17 | 11 |
  | Llama 3.2 (3B) mit RAG | 21 | 2 | 5 |
  | Qwen 3.5 (4B) ohne RAG | 3 | 24 | 1 |
  | Qwen 3.5 (4B) mit RAG | 25 | 1 | 2 |

  → Qwen löst alle 6 Fragen, an denen Llama trotz gefundener Seite scheiterte. Die Suche war gleich,
  also bestätigt das: Der Engpass war das Sprachmodell.
  → Ohne RAG erfindet Qwen mehr als Llama (24 statt 17 falsch). Ein stärkeres Modell ersetzt RAG nicht.
  → 3 richtige Antworten ohne RAG (Fragen 6, 8, 10) sind allgemein geraten, nicht aus den Dokumenten.
- Bewertung Qwen: Vorschläge von Claude, von Hand geprüft.
- Fangfragen Qwen: mit RAG 5/5 korrekt abgelehnt, ohne RAG 0/5.
- Fehler von Qwen mit RAG: Frage 21 falsch (nennt einen Modulbeauftragten aus einem anderen Modul, obwohl die richtige
  Seite auf Platz 1 stand), Frage 23 abgelehnt, obwohl die Info gefunden wurde (Llama löste beide),
  Frage 28 abgelehnt, obwohl das Semester im gefundenen Inhaltsverzeichnis stand (MHB S. 2).
- Claude Sonnet 5.6 (gleiche Suche, gleicher Prompt, bewertung_claude.csv): mit RAG 28/28 richtig,
  ohne RAG 4 richtig, 18 falsch, 6 abgelehnt. Fangfragen: mit RAG 5/5 abgelehnt, ohne RAG 1/5.
  → Auch das große Modell braucht RAG, gibt ohne RAG aber öfter als Qwen zu, dass es etwas nicht weiß (6 statt 1).
  → Bewertung: Vorschläge von Claude, von Hand geprüft.
- Bewertungsregel ohne RAG: abweichender Wert oder nur eine Spanne = falsch, keine Festlegung = abgelehnt.
  Deshalb Qwen Frage 32 nachträglich auf falsch geändert (schätzt einen Termin).
- Chunk-Größe (nur Suche, Hybrid, 28 Fragen, Überlappung je ca. 19 %):

  | Vergleich | 400 | 800 | 1200 |
  |---|---|---|---|
  | gleiche Anzahl (k = 6) | 27/28 | 26/28 | 27/28 |
  | gleiche Textmenge (ca. 4800 Zeichen, k = 12/6/4) | 28/28 | 26/28 | 24/28 |

  → Kleine Abschnitte finden bei gleicher Textmenge mehr richtige Seiten. Unterschied klein (wenige Fragen),
  und k = 12 deckt mehr Seiten ab. Antwortqualität nicht getestet.
  → Entscheidung: 800 bleibt, damit alle Auswertungen vergleichbar sind.

## Generalisierung / Grenzen
- Kopfzeilen-Regex war auf die zwei HSD-PDFs zugeschnitten (Überanpassung an Entwicklungsdaten).
  → Allgemeine Erkennung: Zeilen, die oben/unten auf ≥ 50 % der Seiten wiederkehren, werden entfernt.
  Getestet an PO, Modulhandbuch, Vorlesungsskript und Exposé: entfernt genau die Kopf-/Fußzeilen.
  Wird beim Upload genutzt; die Standard-Pipeline bleibt unverändert, damit die Auswertung vergleichbar bleibt.
- PDF-Upload in der Demo: Besucher können eigene Dokumente testen (Index wird beim Hochladen gebaut).
- Nicht unterstützt / schwierig: eingescannte PDFs (keine OCR), Tabellen, passwortgeschützte PDFs, andere Formate.
- Veraltete Dokumente: Für die PO gibt es eine Änderungssatzung (§ 17 Abs. 7) → System kennt nur, was in data/ liegt.
- Fremde PDFs nicht ins öffentliche Repo laden, nur verlinken.
- Fragen über das ganze Dokument (Anzahl, Übersicht) nicht beantwortbar, weil nur Top 6 abgerufen werden.
- Fragen in einer anderen Sprache als die Dokumente: Suche schlechter (besonders BM25, das exakte Wörter braucht).

## Offene Punkte
- Hybrid-Suche testen ✅ erledigt
- Generierungsfehler: besserer Prompt ✅ getestet (lockerer Prompt halluziniert → verworfen); anderes Modell ✅ Qwen 3.5 (4B) getestet (25 statt 21 richtig)
- Chunk-Größe vergleichen ✅ erledigt (nur Suche); offen: 400 Zeichen auch mit Sprachmodell testen
- Claude als Cloud-Modell ✅ eingebaut, im Chat getestet und vollständig ausgewertet (28/28 mit RAG)
- Testfragen ergänzen, die Schlussfolgern/Rechnen brauchen (z. B. CP nach drei Semestern), weil sich dort Modelle unterscheiden
- Generalisierungstest mit einer PO einer anderen Hochschule (nach dem Training des Modells veröffentlicht)
- Abschnitte an Paragrafen-Grenzen schneiden
