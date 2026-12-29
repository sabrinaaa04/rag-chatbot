"""Aussehen der Weboberfläche: Farben, Schriften, Kopfbereich und Maskottchen.

Hier steht nur Gestaltung. Die Logik bleibt in app.py und rag.py.
Alles funktioniert offline (keine Schriften oder Bilder aus dem Internet).
"""
import base64
from pathlib import Path

import gradio as gr

ASSETS = Path(__file__).parent / "assets"
AVATAR = str(ASSETS / "eule.svg")  # Maskottchen im Chat
_EULE = base64.b64encode((ASSETS / "eule.svg").read_bytes()).decode()

THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="orange",
    neutral_hue="slate",
    radius_size="lg",
    font=("ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"),
).set(
    body_background_fill="#F6F4FF",
    block_border_width="0px",
    block_shadow="0 4px 18px rgba(80, 60, 180, 0.08)",
    button_primary_background_fill="linear-gradient(90deg, #6D4AFF, #FF7A59)",
    button_primary_background_fill_hover="linear-gradient(90deg, #5B3FD9, #F0623F)",
    button_primary_text_color="#ffffff",
)

HEADER_HTML = f"""
<div class="hero">
  <div class="hero-text">
    <div class="hero-badge">Advances in Intelligent Systems</div>
    <h1>Frag die Prüfungsordnung</h1>
    <p>Dein Chatbot fürs Studium: Er sucht die passende Stelle in den Dokumenten
       und antwortet nur damit.</p>
    <div class="chips">
      <span>📄 Antworten mit Quelle</span>
      <span>🚫 erfindet nichts</span>
      <span>🔎 Hybrid-Suche</span>
    </div>
  </div>
  <img class="hero-owl" src="data:image/svg+xml;base64,{_EULE}" alt="Eule mit Doktorhut und Lupe">
</div>
<div class="steps">
  <div class="step"><b>1</b><span>💬 Du stellst eine Frage</span></div>
  <div class="step"><b>2</b><span>🔎 Die Eule sucht passende Textstellen</span></div>
  <div class="step"><b>3</b><span>✅ Antwort mit Seitenangabe</span></div>
</div>
"""

CHAT_PLACEHOLDER = """
<div style="text-align:center; padding: 24px; color:#5B5675">
  <div style="font-size: 40px">🦉</div>
  <b style="font-size: 18px; color:#2A2350">Hallo! Was möchtest du wissen?</b><br>
  Frag mich zum Beispiel nach Fristen, Credit Points oder Prüfungen.
</div>
"""

CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }

/* Kopfbereich */
.hero {
  display: flex; align-items: center; justify-content: space-between; gap: 24px;
  padding: 28px 32px; border-radius: 24px; color: #fff;
  background: linear-gradient(120deg, #6D4AFF 0%, #A24BFF 45%, #FF7A59 100%);
  box-shadow: 0 10px 30px rgba(109, 74, 255, 0.25);
}
.hero h1 { margin: 6px 0 8px; font-size: 40px; line-height: 1.1; color: #fff; }
.hero p { margin: 0; font-size: 17px; line-height: 1.5; max-width: 600px; color: #fff !important; opacity: 0.95; }
.hero-badge {
  display: inline-block; padding: 4px 12px; border-radius: 999px;
  background: rgba(255, 255, 255, 0.2); font-size: 13px; font-weight: 600;
}
.hero-owl { width: 150px; height: 150px; flex: none; filter: drop-shadow(0 8px 12px rgba(0,0,0,0.2)); }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.chips span {
  padding: 6px 12px; border-radius: 999px; font-size: 14px; font-weight: 600;
  background: rgba(255, 255, 255, 0.92); color: #3B2A9E;
}
@media (max-width: 700px) { .hero { flex-direction: column-reverse; text-align: center; } .chips { justify-content: center; } }

/* Drei Schritte */
.steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 14px; }
.step {
  display: flex; align-items: center; gap: 10px; padding: 12px 14px; border-radius: 16px;
  background: #fff; box-shadow: 0 4px 14px rgba(80, 60, 180, 0.08); font-size: 15px; color: #2A2350;
}
.step b {
  display: grid; place-items: center; width: 28px; height: 28px; flex: none; border-radius: 50%;
  background: linear-gradient(135deg, #6D4AFF, #FF7A59); color: #fff;
}
@media (max-width: 700px) { .steps { grid-template-columns: 1fr; } }

/* Karten, Tabs, Chat */
.card { background: #fff; border-radius: 18px; padding: 6px; }
.tab-wrapper button, button[role="tab"] { font-weight: 600 !important; font-size: 15px !important; }
button[role="tab"][aria-selected="true"] { color: #6D4AFF !important; }
#chat { border-radius: 20px !important; background: #fff !important; }
#chat .message.user { background: linear-gradient(135deg, #6D4AFF, #8E6BFF) !important; border: none !important; }
#chat .message.user, #chat .message.user * { color: #fff !important; }
#chat .message.bot { background: #F8F6FF !important; border: 1px solid #E4DEFF !important; }
#chat small { color: #6B6491; }
.examples button, .gallery button { border-radius: 999px !important; background: #fff !important; border: 1px solid #DCD3FF !important; }
.examples button:hover, .gallery button:hover { background: #F1ECFF !important; }
.box-ohne { border-top: 6px solid #FF7A59 !important; background: #FFF6F2 !important; }
.box-mit { border-top: 6px solid #6D4AFF !important; background: #F6F3FF !important; }
.box-ohne .box-ohne, .box-mit .box-mit { border-top: none !important; }
footer { opacity: 0.5; }
"""
