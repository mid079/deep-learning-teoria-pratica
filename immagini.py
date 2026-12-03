"""Il caricamento delle immagini usato dal capitolo 19 in poi.

Dal capitolo 20 lo importiamo da qui invece di ricopiarlo:

    from immagini import carica_mnist
"""
import io
import numpy as np
import pandas as pd
import torch
from PIL import Image
from huggingface_hub import hf_hub_download


def carica_mnist(parte):
    """Le cifre di MNIST da Hugging Face: immagini (n, 28, 28) tra 0 e 1, ed etichette."""
    file = hf_hub_download("ylecun/mnist", f"mnist/{parte}-00000-of-00001.parquet", repo_type="dataset")
    tabella = pd.read_parquet(file)
    immagini = np.stack([np.array(Image.open(io.BytesIO(r["bytes"]))) for r in tabella["image"]])
    return torch.tensor(immagini, dtype=torch.float32) / 255, torch.tensor(tabella["label"].values)
