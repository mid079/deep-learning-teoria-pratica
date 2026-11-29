# Deep Learning. Teoria, matematica e pratica delle reti neurali

**Dal primo neurone ai modelli linguistici: costruisci il tuo GPT con PyTorch**

di Michele di Nuzzo

Questo repository contiene i dati, il codice di ogni capitolo, il codice di supporto e i notebook delle soluzioni del libro.
Tutto il codice dei capitoli si esegue su [Google Colab](https://colab.research.google.com/), senza installare nulla:
le celle del libro scaricano da qui i file che servono.

## Contenuto

| Percorso | Che cosa contiene |
| --- | --- |
| `dati/pinocchio.txt` | *Le avventure di Pinocchio* di Carlo Collodi, ripulito: dal capitolo I alla parola FINE, 240.920 caratteri. È il testo su cui si addestra il GPT del libro. |
| `dati/vendite.csv` | Le vendite giornaliere **simulate** di un negozio di abbigliamento immaginario, dal 1° gennaio 2023 al 31 dicembre 2025, usate nell'Officina B per le previsioni. I numeri sono inventati. |
| `dati/genera_vendite.py` | Lo script che produce `vendite.csv`, con la funzione `media_attesa` usata nell'Officina B. |
| `dati/recensioni/` | 3.000 frasi di recensioni in inglese (Amazon, IMDb, Yelp), etichettate come positive (1) o negative (0). Usate nell'Officina B per il riconoscimento del sentiment. |
| `motore.py` | Il motore di differenziazione automatica costruito nel capitolo 5 (classe `Valore`). |
| `pulizia.py` | Lo script che ha prodotto `pinocchio.txt` dal file originale del Project Gutenberg. |
| `capitoli/` | Un notebook per capitolo con tutto il codice del capitolo, nello stesso ordine del libro (`capitolo_NN.ipynb`, dal capitolo 2: il capitolo 1 non ha codice; `officina_b.ipynb` per l'Officina B). |
| `soluzioni/` | Un notebook per capitolo con il codice delle soluzioni degli esercizi (`capitolo_NN.ipynb`, `officina_b.ipynb`). Il capitolo 1 ha solo esercizi da fare con carta e penna. |

## Come usare i file in Colab

In una cella di Colab:

```python
!wget -q https://raw.githubusercontent.com/mid079/deep-learning-teoria-pratica/main/dati/pinocchio.txt
testo = open("pinocchio.txt", encoding="utf-8").read()
```

Per aprire un notebook di un capitolo o delle soluzioni: in Colab scegliete *File → Apri notebook → GitHub*, incollate l'indirizzo di questo repository e selezionate il notebook.

## Fonti e licenze

- **Codice**: licenza MIT (vedi `LICENSE`).
- **Pinocchio**: Carlo Collodi, *Le avventure di Pinocchio. Storia di un burattino*, edizione Bemporad del 1902 illustrata da Carlo Chiostri, dal Project Gutenberg (eBook n. 52484). Il testo è di pubblico dominio; dal file sono state tolte le parti aggiunte dal Project Gutenberg, le didascalie delle illustrazioni e l'indice (vedi `pulizia.py`).
- **Recensioni**: *Sentiment Labelled Sentences*, licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I file sono distribuiti senza modifiche, con il loro `readme.txt` originale.
  - Kotzias, D. (2015). *Sentiment Labelled Sentences* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57604
  - Kotzias, D., Denil, M., de Freitas, N., Smyth, P. (2015). *From Group to Individual Labels Using Deep Features*. KDD 2015.
