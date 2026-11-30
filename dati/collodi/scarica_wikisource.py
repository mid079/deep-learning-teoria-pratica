"""Scarica da it.wikisource.org il wikitesto di quattro opere di Carlo Collodi (cartella wikisource/)."""
import subprocess, time, urllib.parse
UA = "deep-learning-book-corpus/1.0 (educational script)"
def raw(titolo):
    """Il wikitesto di una pagina di it.wikisource (endpoint action=raw)."""
    url = "https://it.wikisource.org/w/index.php?" + urllib.parse.urlencode({"title": titolo, "action": "raw"})
    for tentativo in range(6):
        r = subprocess.run(["curl", "-sS", "-m", "60", "-A", UA, "-w", "\n%{http_code}", url], capture_output=True, text=True)
        corpo, _, codice = r.stdout.rpartition("\n")
        time.sleep(1.2)
        if codice == "200": return corpo
        if codice == "404": return None
        print("  ", codice, "attendo", 20 * (tentativo + 1), flush=True); time.sleep(20 * (tentativo + 1))
    raise RuntimeError(titolo)

import json, os, re


OPERE = ["I racconti delle fate", "I ragazzi grandi", "Storie allegre", "Occhi e nasi"]
LINK = re.compile(r"\{\{\s*[Tt]esto\s*\|\s*([^|}]+)")
PAGES = re.compile(r'<pages\s+index="([^"]+)"\s+from="?(\d+)"?\s+to="?(\d+)"?')

def raccogli(titolo, visti, corpi, scansioni):
    """Percorre l'indice di un'opera: testo diretto in corpi, pagine scansionate in scansioni."""
    if titolo in visti: return
    visti.add(titolo)
    w = raw(titolo)
    if w is None: print("  mancante:", titolo); return
    for indice, da, a in PAGES.findall(w):
        for n in range(int(da), int(a) + 1): scansioni.add((indice, n))
    figli = [(titolo + l.strip()) if l.strip().startswith("/") else l.strip() for l in LINK.findall(w)]
    figli = [f for f in figli if f not in visti and not f.startswith("Autore")]
    if figli:
        for f in figli: raccogli(f, visti, corpi, scansioni)
    elif not PAGES.search(w):
        corpi.append((titolo, w))
        print("  ", titolo, len(w), flush=True)

os.makedirs("wikisource", exist_ok=True)
for opera in OPERE:
    print(opera, flush=True)
    corpi, scansioni = [], set()
    raccogli(opera, set(), corpi, scansioni)
    pagine = []
    for indice, n in sorted(scansioni):
        pagine.append((f"Pagina:{indice}/{n}", raw(f"Pagina:{indice}/{n}") or ""))
    print("  pagine scansionate:", len(pagine), flush=True)
    json.dump({"corpi": corpi, "pagine": pagine}, open(f"wikisource/{opera}.json", "w"), ensure_ascii=False)
