"""Ripulisce i testi OCR di archive.org (Google Books e microfilm) nello stile di pinocchio.txt.
I file di partenza sono il formato FULL TEXT di archive.org, salvati in ocr/firenze.txt, ocr/vapore.txt, ocr/giannettino.txt."""
import re
from pulisci_wikisource import normalizza, impagina

LIBRI = {  # file: (prima riga, ultima riga, parole delle intestazioni di pagina, titolo)
    "firenze": (50, 12248, ("MISTERI", "FIRENZE"), "I misteri di Firenze, vol. I (1857)"),
    "vapore": (494, 8910, ("ROMANZO", "VAPORE"), "Un romanzo in vapore (1856)"),
    "giannettino": (584, 15344, ("GIANNETTINO",), "Giannettino (1877, ed. 1892)"),
}
USCITA = {"firenze": "misteri_di_firenze", "vapore": "romanzo_in_vapore", "giannettino": "giannettino"}
AMMESSI = set(open("../pinocchio.txt", encoding="utf-8").read()) | set("éóÀÉÒÙÌ\"'’‘“”«»—–―-0123456789")
ELISIONE = r"\b(l|L|dell|Dell|nell|Nell|all|All|dall|Dall|sull|Sull|coll|Coll|un|Un|d|D|c|C|s|S|m|t|v|n|quest|Quest|quell|Quell|nessun|tutt|com|dov|Dov|anch|senz|ch|tant|grand|sant|bell|buon|mezz|qualcun|cent|vent|neanch)['’] +(?=\w)"

def riga_da_buttare(r, parole_testata):
    s = r.strip()
    if not s: return False
    lettere = sum(c.isalpha() for c in s)
    if re.search(r"by\s+Go", s) or re.search(r"Dig\w*z\w*d", s): return True     # filigrana di Google
    if len(s) < 60 and sum(w in s for w in parole_testata) >= 1 and s.upper() == s: return True  # testatina
    if re.fullmatch(r"[—\-\s\dIVXLCivxlc.]*", s): return True                      # numeri di pagina e capitolo
    if lettere < 0.6 * len(s.replace(" ", "")): return True                       # sporcizia della scansione
    if len(s) <= 3 and not s.endswith(("!", "?", ".")): return True
    return s in ("Giannettino.",)                                                  # segnatura in fondo pagina

def unisci(blocchi):
    """Ricuce le righe in paragrafi: a capo, sillabe spezzate e paragrafi interrotti dal cambio pagina."""
    paragrafi = []
    for b in blocchi:
        righe = [r.strip() for r in b.split("\n") if r.strip()]
        if not righe: continue
        p = righe[0]
        for r in righe[1:]:
            p = p[:-1] + r if p.endswith("-") and r[:1].islower() else p + " " + r
        if paragrafi and (paragrafi[-1].endswith("-") or not re.search(r"[.!?»:—]$", paragrafi[-1])) and p[:1].islower():
            prec = paragrafi.pop()
            p = prec[:-1] + p if prec.endswith("-") else prec + " " + p
        paragrafi.append(p)
    return paragrafi

def pulisci(nome):
    da, a, testata, _ = LIBRI[nome]
    righe = open(f"ocr/{nome}.txt", encoding="utf-8").read().replace("\r\n", "\n").split("\n")[da - 1 : a]
    righe = ["" if riga_da_buttare(r, testata) else re.sub(r"\s+", " ", r) for r in righe]
    paragrafi = unisci("\n".join(righe).split("\n\n"))
    testo = "\n\n".join(paragrafi)
    testo = re.sub(r"\b1['’]", "l'", testo)                             # l'apostrofo letto come uno
    testo = re.sub(ELISIONE, lambda m: m.group(1) + "'", testo)        # dell' Arno -> dell'Arno
    testo = re.sub(r" +([,;:.!?])", r"\1", testo)                      # spazio prima della punteggiatura
    testo = "".join(c for c in testo if c in AMMESSI or c in " \n")
    return impagina(normalizza(testo))

if __name__ == "__main__":
    for nome in LIBRI:
        t = pulisci(nome)
        open(f"{USCITA[nome]}.txt", "w", encoding="utf-8").write(t + "\n")
        print(nome, len(t))
