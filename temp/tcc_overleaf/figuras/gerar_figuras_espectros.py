"""Gera as Figuras 12 e 13 do TCC (médias espectrais e diferenças entre médias).

Mesma lógica de notebooks/media.ipynb (células 3 e 5), com o mesmo tamanho de
figura, sem título interno e com a unidade (nm) no eixo x.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = next(p for p in AQUI.parents if (p / "dataset").is_dir())
DATASET = RAIZ / "dataset" / "dataset_adulterados.dat"

EXTRA_A_LABELS = {
    "Pilao_sample", "Evolutto_sample", "Do_Ponto_sample", "America_sample", "Coamo_sample",
}
LABELS_ADULTERADOS = {
    "Terra_da_Gente_11pc", "Jangadinha_1_63pc", "Gosto_bom_1_6pc",
    "Mio_do_PR_1_04pc", "Balaio_1_1pc", "Forte_1_4pc",
}


def classificar_label(label):
    grupo = str(label).strip()
    if grupo in LABELS_ADULTERADOS:
        return "C"
    if grupo.startswith("A") or grupo in EXTRA_A_LABELS:
        return "A"
    if grupo.startswith("R"):
        return "R"
    return None


def carregar():
    df = pd.read_csv(DATASET, sep=";", header=None, low_memory=False)
    # Remove a faixa do laser de 266 nm (~265,1-267,0 nm), igual a validacao.ipynb
    df = df.drop(df.index[1206:1238]).reset_index(drop=True)
    wavelengths = pd.to_numeric(df.iloc[1:, 0], errors="coerce").to_numpy()
    grupos = df.iloc[0, 1:].map(lambda s: str(s).strip()).to_numpy()
    classes = np.array([classificar_label(g) for g in grupos], dtype=object)
    spectra = df.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy().T
    return wavelengths, classes, spectra


def media_classe(classes, spectra, classe):
    mask = classes == classe
    return spectra[mask].mean(axis=0), int(mask.sum())


def main():
    wl, classes, spectra = carregar()
    media_a, n_a = media_classe(classes, spectra, "A")
    media_r, n_r = media_classe(classes, spectra, "R")
    media_c, n_c = media_classe(classes, spectra, "C")

    # Figura 12 - comparação entre os espectros médios (mesmo tamanho: 16 x 7)
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(wl, media_r, color="tab:green", linewidth=2.2, label=f"Robusta (R) - {n_r} amostras")
    ax.plot(wl, media_c, color="tab:orange", linewidth=2.2, label=f"Arábica Adulterado (C) - {n_c} amostras")
    ax.plot(wl, media_a, color="tab:blue", linewidth=2.2, label=f"Arábica (A) - {n_a} amostras")
    y_min = min(media_a.min(), media_r.min(), media_c.min(), 0)
    y_max = max(media_a.max(), media_r.max(), media_c.max(), 0)
    pad = 0.05 * max(abs(y_min), abs(y_max), 1.0)
    ax.set_ylim(y_min - pad, y_max + pad)
    ax.set_xlabel("Comprimento de onda (nm)", fontsize=12)
    ax.set_ylabel("Intensidade média", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(AQUI / "fig12_medias_espectrais.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    # Figura 13 - diferenças entre os espectros médios (mesmo tamanho: 12 x 6)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(wl, media_a - media_r, color="tab:red", linewidth=2.2, label="Arabica (A) - Robusta (R)")
    ax.plot(wl, media_a - media_c, color="tab:purple", linewidth=2.2, label="Arabica (A) - Arabica Adulterado (C)")
    ax.plot(wl, media_c - media_r, color="tab:brown", linewidth=2.2, label="Arábica Adulterado (C) - Robusta (R) ")
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Comprimento de onda (nm)")
    ax.set_ylabel("Diferenca de intensidade media")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(AQUI / "fig13_diferencas_medias.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    print(f"A={n_a}  R={n_r}  C={n_c}  pontos={len(wl)}  faixa={wl.min():.1f}-{wl.max():.1f} nm")


if __name__ == "__main__":
    main()
