"""Trasforma il wikitesto scaricato da Wikisource in testo semplice, nello stile di pinocchio.txt."""
import json, re, textwrap, collections

def template(m):
    """Sostituisce un template {{nome|...}} con il testo che mostra (o con niente)."""
    parti = m.group(1).split("|")
    nome = parti[0].strip().lower()
    if nome == "pt": return parti[2] if len(parti) > 2 else ""          # parola spezzata tra due pagine
    if nome in ("sc", "autorecitato", "testocitato", "w", "wl", "ac", "ec", "smaller", "small", "larger", "type"):
        return parti[-1]                                                # testo con un po' di formattazione
    return ""                                                           # titoli centrati, righe, figure...

def in_testo(w):
    w = re.sub(r"<noinclude>.*?</noinclude>", "", w, flags=re.S)
    w = re.sub(r"<!--.*?-->", "", w, flags=re.S)
    w = re.sub(r"<ref[^>/]*>.*?</ref>|<ref[^>]*/>", "", w, flags=re.S)
    for _ in range(4):                                                  # template annidati, dall'interno
        w = re.sub(r"\{\{([^{}]*)\}\}", template, w)
    w = re.sub(r"\[\[[a-z]{2,3}:[^\]]*\]\]", "", w)                    # collegamenti ad altre lingue
    w = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", w)             # [[pagina|testo]] -> testo
    w = re.sub(r"<br\s*/?>", "\n", w)
    w = re.sub(r"<[^>]+>", "", w)                                       # gli altri tag HTML
    w = w.replace("'''", "").replace("''", "")                          # grassetto e corsivo
    righe = [r for r in w.split("\n") if not r.strip().startswith(("=", "{|", "|", "!", "__"))]
    return "\n".join(r.lstrip(":* ") for r in righe)

def normalizza(t):
    for a, b in {"’": "'", "‘": "'", "“": "«", "”": "»", "―": "—", "–": "—", " ": " ", "…": "...."}.items():
        t = t.replace(a, b)
    t = re.sub(r'"([^"\n]*)"', r"«\1»", t)                              # virgolette diritte in coppia
    t = re.sub(r"(?m)^\s*-\s+", "— ", t)                                # dialoghi col trattino
    t = re.sub(r" +- +", " — ", t)                                      # incisi col trattino
    t = re.sub(r"[ \t]+", " ", t)
    return t

def impagina(t):
    """Paragrafi separati da una riga vuota, righe lunghe al massimo 72 caratteri come in Pinocchio."""
    paragrafi = [" ".join(p.split()) for p in re.split(r"\n\s*\n", t)]
    return "\n\n".join(textwrap.fill(p, 72) for p in paragrafi if len(p) > 1)

OPERE = ["I racconti delle fate", "I ragazzi grandi", "Storie allegre", "Occhi e nasi"]
NOMI = {"I racconti delle fate": "racconti_delle_fate", "I ragazzi grandi": "ragazzi_grandi",
        "Storie allegre": "storie_allegre", "Occhi e nasi": "occhi_e_nasi"}
if __name__ == "__main__":
    for opera in OPERE:
        d = json.load(open(f"wikisource/{opera}.json"))
        if d["pagine"]:
            grezzo = "\n".join(in_testo(w) for _, w in d["pagine"])      # pagine dello stesso libro
        else:
            grezzo = "\n\n".join(in_testo(w) for _, w in d["corpi"])
        testo = impagina(normalizza(grezzo))
        open(f"{NOMI[opera]}.txt", "w", encoding="utf-8").write(testo + "\n")
        print(opera, len(testo))
