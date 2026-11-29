"""Prepara dati/pinocchio.txt dal file Gutenberg n. 52484 (52484-0.txt)."""
import re, sys
grezzo = open(sys.argv[1], encoding="utf-8").read().replace("\r\n", "\n")
righe = grezzo.split("\n")
inizio = righe.index("I.")              # primo capitolo
fine = righe.index("INDICE")            # indice finale
testo = "\n".join(righe[inizio:fine])
testo = re.sub(r"[ \t]*\[Illustrazione:.*?\]\n?", "", testo, flags=re.S)  # didascalie
testo = testo.replace("_", "").replace("\xa0", " ")                       # corsivi, spazi speciali
testo = re.sub(r"\n{3,}", "\n\n", testo).strip() + "\n"
open(sys.argv[2], "w", encoding="utf-8").write(testo)
print(len(testo), "caratteri")
