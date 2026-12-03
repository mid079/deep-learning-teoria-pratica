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
| `dati/collodi/` | Altre sette opere di Carlo Collodi, ripulite nello stesso formato di `pinocchio.txt` (righe di 72 caratteri, paragrafi separati da una riga vuota, lineette nei dialoghi), per l'Officina C: *I racconti delle fate* (1875), *Occhi e nasi* (1881), *Storie allegre* (1887) e *I ragazzi grandi* da Wikisource; *Giannettino* (1877, ed. 1892), *I misteri di Firenze* (vol. I, 1857) e *Un romanzo in vapore* (1856) dall'OCR delle scansioni di archive.org, più sporco (circa 5–8 parole su cento contengono errori di lettura). In tutto, con Pinocchio, 2.389.977 caratteri. Nella cartella ci sono anche gli script che li hanno prodotti: `scarica_wikisource.py`, `pulisci_wikisource.py`, `pulisci_ocr.py`. |
| `dati/carburante.csv` | 398 automobili (1970–1982) con consumo e caratteristiche tecniche: il dataset Auto MPG, nella versione con l'origine scritta per esteso distribuita dal progetto seaborn. Officina A. |
| `dati/diagnosi.csv` | 569 casi con 30 misure dei nuclei cellulari e la diagnosi (M maligno, B benigno): il dataset Breast Cancer Wisconsin (Diagnostic), dalla copia inclusa in scikit-learn, con i nomi delle colonne. Officina A. **Solo per esercizio, non è uno strumento medico.** |
| `dati/fiori.csv` | 150 fiori di iris di tre specie con quattro misure: il dataset Iris di Fisher, dalla copia inclusa in scikit-learn, con i nomi delle colonne in italiano. Officina A. |
| `dati/vendite.csv` | Le vendite giornaliere **simulate** di un negozio di abbigliamento immaginario, dal 1° gennaio 2023 al 31 dicembre 2025, usate nell'Officina B per le previsioni. I numeri sono inventati. |
| `dati/genera_vendite.py` | Lo script che produce `vendite.csv`, con la funzione `media_attesa` usata nell'Officina B. |
| `dati/recensioni/` | 3.000 frasi di recensioni in inglese (Amazon, IMDb, Yelp), etichettate come positive (1) o negative (0). Usate nell'Officina B per il riconoscimento del sentiment. |
| `motore.py` | Il motore di differenziazione automatica costruito nel capitolo 5 (classe `Valore`). |
| `dati/grillo/` | *Le domande del Grillo*, il dataset di istruzioni del capitolo 15, scritto per questo libro: 60 fatti di Pinocchio con tre domande ciascuno e 10 domande libere, 190 coppie domanda-risposta in `domande_grillo.jsonl` (campi `fatto`, `gruppo`, `domanda`, `risposta`; gruppi `addestramento`, `riformulata`, `nuovo`). `fatti.py` contiene i fatti, `costruisci_domande.py` produce il file con la divisione fissa (seme 2026). Per il capitolo 17, `preferenze_grillo.jsonl` contiene le *Preferenze del Grillo*: 156 domande, ciascuna con una risposta preferita e una rifiutata (campi `fatto`, `gruppo`, `domanda`, `preferita`, `rifiutata`, `vera`; gruppi `noto`, `sconosciuto`, `fuori` per l'addestramento, `prova_sconosciuto` e `prova_fuori` per la prova); lo produce `costruisci_preferenze.py`. Per il capitolo 18, `chiavi.py` dà per ogni fatto le parole chiave di una risposta giusta e un passo di Pinocchio che la contiene. |
| `minigpt.py` | Il mini-GPT del capitolo 13 (classi `MoltiSguardi`, `Blocco`, `MiniGPT`) con la preparazione dei dati di Pinocchio (`dati_pinocchio`, `finestre`). Dal capitolo 14 in poi si importa da qui invece di ricopiarlo. |
| `pulizia.py` | Lo script che ha prodotto `pinocchio.txt` dal file originale del Project Gutenberg. |
| `modelli/lstm_capitolo_9.pt` | I parametri della LSTM finale del capitolo 9 (perdita di verifica 1,365), salvati con `torch.save(m.state_dict(), ...)`. Servono al capitolo 11 per esplorare gli embedding senza riaddestrare il modello. |
| `grillo.py` | Gli strumenti del capitolo 15 per l'assistente del Grillo (`allarga`, `lotto`, `perdita_risposte`, `rispondi`, `pagella`, il vocabolario e il token di fine). Dal capitolo 16 in poi si importano da qui. Legge dalla cartella corrente `vocabolario_collodi.json`, `minigpt_collodi_pinocchio.pt` e `domande_grillo.jsonl`. |
| `immagini.py` | Gli strumenti per le immagini del capitolo 19: `carica_mnist`, che scarica le cifre di MNIST da Hugging Face, e il mini-CLIP (`MiniClip`, `codifica`, `prepara`, `descrivi`). Dal capitolo 20 in poi si importano da qui. |
| `unet.py` | La U-Net del capitolo 21 (`tempo_sinusoidale`, `BloccoConv`, `UNet`), che indovina il rumore in un'immagine sporca. |
| `modelli/minigpt_capitolo_13.pt` | I parametri del mini-GPT del capitolo 13 (Transformer a 4 blocchi, perdita di verifica 1,353). Il capitolo 14 li ricarica con `minigpt.py` per studiare perplessità, temperatura, top-k e top-p. |
| `modelli/miniclip_capitolo_19.pt` | I parametri del mini-CLIP del capitolo 19 (la CNN «occhio» e il GPT a caratteri «lettore»). Il capitolo 21 riusa il lettore per guidare la diffusione con il testo. |
| `modelli/matita_capitolo_21.pt` | I parametri della U-Net del capitolo 21 (293.505), allenata per 6.000 passi a togliere il rumore dalle cifre guidata dal lettore del mini-CLIP. La usano le soluzioni degli esercizi. |
| `modelli/minigpt_collodi.pt` | Il mini-GPT grande (D = 192, 6 teste, 6 strati, vocabolario di 77 caratteri) addestrato nell'Officina C per 10.000 passi su tutto Collodi: perdita di verifica su Pinocchio 1,209. |
| `modelli/minigpt_collodi_pinocchio.pt` | Lo stesso modello dopo 1.500 passi di fine-tuning sul solo Pinocchio (perdita di verifica 1,174; minimo 1,1725 al passo 1.000). |
| `modelli/vocabolario_collodi.json` | I 77 caratteri del vocabolario dell'Officina C, nell'ordine degli indici del modello. |
| `modelli/assistente_grillo.pt` | L'assistente del capitolo 15: il modello precedente con un token in più (⟨fine⟩, numero 77), addestrato per 800 passi sulle *Domande del Grillo* con la loss mascherata. Lo usano le soluzioni degli esercizi e il capitolo 16. |
| `modelli/assistente_dpo.pt` | L'assistente del capitolo 17 dopo DPO con la loss sulla risposta preferita (β = 0,1, α = 1, learning rate 5·10⁻⁵, 200 passi): risponde giusto al 98% dei fatti noti e dice «Non lo so.» all'83% delle domande fuori da Pinocchio. Lo usa il laboratorio del capitolo 17. |
| `modelli/vae_capitolo_20.pt` | I parametri del VAE del capitolo 20 (spazio latente di 2 numeri, 6.000 passi, perdita 146 di cui circa 6 di KL). Lo usa il laboratorio del capitolo 20. |
| `modelli/adattatore_qwen_grillo/` | L'adattatore LoRA del capitolo 16 (r = 8, α = 16, su tutti gli strati lineari; 4.399.104 parametri, 17 MB) per [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), addestrato per 200 passi da 4 esempi sulle *Domande del Grillo*. Si carica con `PeftModel.from_pretrained` sopra il modello scaricato da Hugging Face, che non è nel repository (licenza Apache 2.0). |
| `modelli/adattatore_qwen_dpo/` | Il secondo adattatore LoRA del capitolo 17 (r = 8, α = 16), addestrato con DPO più la loss sulla risposta preferita (β = 0,1, α = 1, 100 passi da 4 coppie) sopra Qwen2.5-0.5B-Instruct con `adattatore_qwen_grillo` fuso nei pesi. |
| `capitoli/` | Un notebook per capitolo con tutto il codice del capitolo, nello stesso ordine del libro (`capitolo_NN.ipynb`, dal capitolo 2 al 21: il capitolo 1 non ha codice; `officina_a.ipynb`, `officina_b.ipynb`, `officina_c.ipynb` e `officina_d.ipynb` per le officine). |
| `soluzioni/` | Un notebook per capitolo con il codice delle soluzioni degli esercizi (`capitolo_NN.ipynb`, `officina_a.ipynb`, `officina_b.ipynb`, `officina_c.ipynb`, `officina_d.ipynb`). Il capitolo 1 ha solo esercizi da fare con carta e penna. |
| `figure/` | Le figure del libro, una cartella per capitolo (`capitolo_NN/`, `officina_a/`, `officina_b/`, `officina_c/`, `officina_d/`): i grafici prodotti dal codice, gli schemi del capitolo 1 e, in `PROMPT.md`, i prompt delle illustrazioni da generare. |

## I laboratori

Ogni capitolo e ogni Officina hanno un laboratorio interattivo sul sito dell'autore, nella serie «Dentro il burattino»: si usa nel browser senza installare nulla, e dove il libro addestra una rete la fa girare con i suoi pesi. Ogni laboratorio ha un articolo con tre esperimenti e lo stesso esperimento in Python, che scarica dati e modelli da questo repository. L'indice della serie è su [micheledinuzzo.it/dl](https://micheledinuzzo.it/dl); i QR code dei riquadri del libro sono nella cartella `laboratori/qr/`.

| Capitolo | Titolo del capitolo | Laboratorio | Indirizzo |
|---|---|---|---|
| 1 | Intelligenza artificiale, machine learning e deep learning | Il maestro dentro il testo | [micheledinuzzo.it/dl/01](https://micheledinuzzo.it/dl/01) |
| 2 | Numeri in fila | Pinocchio diventa numeri | [micheledinuzzo.it/dl/02](https://micheledinuzzo.it/dl/02) |
| 3 | Contare per prevedere | Il dado truccato | [micheledinuzzo.it/dl/03](https://micheledinuzzo.it/dl/03) |
| 4 | Il primo neurone | Il neurone che impara a contare | [micheledinuzzo.it/dl/04](https://micheledinuzzo.it/dl/04) |
| 5 | Il motore | Il motore all'indietro | [micheledinuzzo.it/dl/05](https://micheledinuzzo.it/dl/05) |
| 6 | La rete multilivello | Piegare la retta | [micheledinuzzo.it/dl/06](https://micheledinuzzo.it/dl/06) |
| 7 | Arriva PyTorch | La rete di Bengio | [micheledinuzzo.it/dl/07](https://micheledinuzzo.it/dl/07) |
| 8 | Addestrare bene | Addestrare bene | [micheledinuzzo.it/dl/08](https://micheledinuzzo.it/dl/08) |
| Officina A | Previsioni e diagnosi | La soglia della diagnosi | [micheledinuzzo.it/dl/a](https://micheledinuzzo.it/dl/a) |
| 9 | Dare memoria alla rete | La memoria del burattino | [micheledinuzzo.it/dl/09](https://micheledinuzzo.it/dl/09) |
| Officina B | Serie e sentimenti | Il sacco e la rete | [micheledinuzzo.it/dl/b](https://micheledinuzzo.it/dl/b) |
| 10 | I token | Il fabbricante di token | [micheledinuzzo.it/dl/10](https://micheledinuzzo.it/dl/10) |
| 11 | Lo spazio delle parole | La mappa delle parole | [micheledinuzzo.it/dl/11](https://micheledinuzzo.it/dl/11) |
| 12 | L'attenzione | Dove guarda Pinocchio | [micheledinuzzo.it/dl/12](https://micheledinuzzo.it/dl/12) |
| 13 | Il Transformer | Sedici sguardi | [micheledinuzzo.it/dl/13](https://micheledinuzzo.it/dl/13) |
| 14 | Addestrare il mini-GPT | Il termometro del burattino | [micheledinuzzo.it/dl/14](https://micheledinuzzo.it/dl/14) |
| Officina C | Il GPT di tutto Collodi | Otto libri e uno | [micheledinuzzo.it/dl/c](https://micheledinuzzo.it/dl/c) |
| 15 | Dal modello all'assistente | Il Grillo risponde | [micheledinuzzo.it/dl/15](https://micheledinuzzo.it/dl/15) |
| 16 | Adattare con poco: LoRA e quantizzazione | Quanti bit servono | [micheledinuzzo.it/dl/16](https://micheledinuzzo.it/dl/16) |
| 17 | Allineare: insegnare a dire «non lo so» | Imparare a dire «non lo so» | [micheledinuzzo.it/dl/17](https://micheledinuzzo.it/dl/17) |
| 18 | Dare i fatti al modello: la generazione aumentata dal recupero | Il Grillo con il libro aperto | [micheledinuzzo.it/dl/18](https://micheledinuzzo.it/dl/18) |
| 19 | Gli occhi | Gli occhi del burattino | [micheledinuzzo.it/dl/19](https://micheledinuzzo.it/dl/19) |
| Officina D | Foto a colori | Trentadue per trentadue | [micheledinuzzo.it/dl/d](https://micheledinuzzo.it/dl/d) |
| 20 | Immaginare | Il piano delle cifre | [micheledinuzzo.it/dl/20](https://micheledinuzzo.it/dl/20) |
| 21 | La matita | La matita | [micheledinuzzo.it/dl/21](https://micheledinuzzo.it/dl/21) |

## Come usare i file in Colab

In una cella di Colab:

```python
!wget -q https://raw.githubusercontent.com/mid079/deep-learning-teoria-pratica/main/dati/pinocchio.txt
testo = open("pinocchio.txt", encoding="utf-8").read()
```

Per aprire un notebook di un capitolo o delle soluzioni: in Colab scegliete *File → Apri notebook → GitHub*, incollate l'indirizzo di questo repository e selezionate il notebook.

## Le figure

La cartella `figure/` contiene le figure del libro, con il nome `figura_<capitolo>_<numero>.png`: per esempio `figure/capitolo_04/figura_4_3.png`, o `figure/officina_c/figura_C_2.png` per le officine. Sono a 300 dpi.

- **I grafici** sono prodotti dal codice del capitolo, che li precede nel testo: eseguendo il notebook del capitolo si ottiene la stessa immagine. Per i grafici che richiedono addestramenti lunghi (le figure 14.4 e 14.5, 16.2, 17.1, 18.3, C.1, C.3 e C.4) la figura è stata disegnata con lo stesso codice a partire dai risultati di quelle corse.
- **Gli schemi del capitolo 1** vengono dalla prima edizione del libro.
- **Le illustrazioni** (schemi di reti, grafi, il neurone, il blocco del Transformer…) nascono da un prompt per un generatore di immagini, che indica anche le scritte da mettere nell'immagine. `figure/PROMPT.md` elenca tutti i prompt, con il nome del file in cui salvare l'immagine.

## Fonti e licenze

- **Codice e figure**: licenza MIT (vedi `LICENSE`).
- **Pinocchio**: Carlo Collodi, *Le avventure di Pinocchio. Storia di un burattino*, edizione Bemporad del 1902 illustrata da Carlo Chiostri, dal Project Gutenberg (eBook n. 52484). Il testo è di pubblico dominio; dal file sono state tolte le parti aggiunte dal Project Gutenberg, le didascalie delle illustrazioni e l'indice (vedi `pulizia.py`).
- **Recensioni**: *Sentiment Labelled Sentences*, licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I file sono distribuiti senza modifiche, con il loro `readme.txt` originale.
  - Kotzias, D. (2015). *Sentiment Labelled Sentences* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57604
  - Kotzias, D., Denil, M., de Freitas, N., Smyth, P. (2015). *From Group to Individual Labels Using Deep Features*. KDD 2015.
- **Auto MPG** (`carburante.csv`): Quinlan, R. (1993). *Auto MPG* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H — licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copia tratta da [seaborn-data](https://github.com/mwaskom/seaborn-data) (`mpg.csv`), senza modifiche.
- **Breast Cancer Wisconsin (Diagnostic)** (`diagnosi.csv`): Wolberg, W., Mangasarian, O., Street, N., Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B — licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copia tratta da scikit-learn; modifiche: nomi delle colonne aggiunti, diagnosi scritta come M/B.
- **Iris** (`fiori.csv`): Fisher, R. A. (1936). *Iris* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76 — licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copia tratta da scikit-learn; modifiche: nomi delle colonne in italiano, specie scritta per esteso.
- **Vendite** (`vendite.csv`): dati simulati, prodotti da `genera_vendite.py`; non descrivono un negozio reale.
- **MNIST** (capitolo 19): LeCun, Y., Cortes, C., Burges, C. J. C. *The MNIST database of handwritten digits*. Non è nel repository: i notebook lo scaricano dalla copia su Hugging Face ([`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist)), distribuita con licenza MIT.
- **CIFAR-10** (Officina D): Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Non è nel repository: i notebook lo scaricano dalla copia su Hugging Face ([`uoft-cs/cifar10`](https://huggingface.co/datasets/uoft-cs/cifar10)). Il modello pre-addestrato dell'officina è `resnet18.a1_in1k` della libreria `timm` (licenza Apache 2.0).
- **Le domande del Grillo** (`dati/grillo/`): scritte per questo libro a partire da *Le avventure di Pinocchio*; stessa licenza MIT del codice.
- **Altre opere di Collodi** (`dati/collodi/`): testi di pubblico dominio (Carlo Collodi è morto nel 1890).
  - *I racconti delle fate*, *Occhi e nasi*, *Storie allegre*, *I ragazzi grandi*: trascrizioni di [Wikisource in italiano](https://it.wikisource.org/wiki/Autore:Carlo_Collodi), distribuite con licenza [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); i file di questa cartella sono una rielaborazione (note, numeri di pagina e intestazioni tolti, tipografia uniformata, righe riformattate) e restano sotto la stessa licenza. *I racconti delle fate* sono traduzioni libere di Collodi da Perrault, Madame d'Aulnoy e Madame Leprince de Beaumont.
  - *Giannettino* (Bemporad, 1892), dalla scansione del microfilm della Columbia University Libraries su archive.org; *I misteri di Firenze*, vol. I (Fioretti, 1857) e *Un romanzo in vapore* (Mariani, 1856), dalle scansioni di Google Books su archive.org. Testo ricavato dall'OCR e ripulito con `pulisci_ocr.py`; restano errori di lettura.
