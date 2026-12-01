from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def ensure_parent_dir(path: str | Path) -> Path:
    p = Path(path)
    p_parent = p.parent
    p_parent.mkdir(parents=True, exist_ok=True)
    return p


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def save_json(obj: Any, output_path: str | Path) -> Path:
    output_file = ensure_parent_dir(output_path)
    with Path(output_file).open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    return Path(output_file)


def load_json(input_path: str | Path) -> Any:
    with Path(input_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_joblib(obj: Any, output_path: str | Path) -> Path:
    output_file = ensure_parent_dir(output_path)
    joblib.dump(obj, output_file)
    return Path(output_file)


def load_joblib(path: str | Path) -> Any:
    return joblib.load(path)


def save_keras_model(model, output_path: str | Path, save_format: str | None = None) -> Path:
    """Salva um modelo Keras/TensorFlow. Se o pacote não estiver disponível, lança ImportError."""
    try:
        from tensorflow import keras
    except Exception as e:
        raise ImportError("TensorFlow/Keras não disponível: %s" % e)

    output_file = ensure_parent_dir(output_path)
    # Keras deteta o formato pelo sufixo .keras/.h5 ou pelo argumento save_format
    model.save(output_file, save_format=save_format)  # type: ignore[arg-type]
    return Path(output_file)


def load_keras_model(path: str | Path):
    try:
        from tensorflow import keras
    except Exception as e:
        raise ImportError("TensorFlow/Keras não disponível: %s" % e)

    return keras.models.load_model(path)


# Amostras de Arabica cujo nome nao comeca com "A".
EXTRA_ARABICA_LABELS = {
    "Pilao_sample",
    "Evolutto_sample",
    "Do_Ponto_sample",
    "America_sample",
    "Coamo_sample",
}

# Amostras apreendidas pelo MAPA (classe Arabica adulterado).
ADULTERATED_LABELS = {
    "Terra_da_Gente_11pc",
    "Jangadinha_1_63pc",
    "Gosto_bom_1_6pc",
    "Mio_do_PR_1_04pc",
    "Balaio_1_1pc",
    "Forte_1_4pc",
}


def load_coffee_3classes(
    file_path: str | Path,
    remove_range: tuple[float, float] | None = (265.0, 267.0),
):
    """Le o dataset LIBS (.dat) e devolve X, y, groups e os comprimentos de onda.

    Formato esperado: primeira linha = nomes das amostras, primeira coluna =
    comprimento de onda (nm); cada coluna seguinte e um espectro.
    Classes: 'A' (Arabica), 'C' (Arabica adulterado), 'R' (Robusta).
    remove_range: faixa [min, max] em nm removida dos espectros (linha do laser).
    """
    import numpy as np

    df = pd.read_csv(file_path, sep=";", header=None, low_memory=False)

    sample_names = df.iloc[0, 1:].values.astype(str)
    wavelengths = df.iloc[1:, 0].values.astype(float)
    X_full = df.iloc[1:, 1:].values.astype(float).T

    removed = np.zeros(len(wavelengths), dtype=bool)
    if remove_range is not None:
        low, high = remove_range
        removed = (wavelengths >= low) & (wavelengths <= high)
        X_full = X_full[:, ~removed]

    X, y, groups = [], [], []
    for spectrum, name in zip(X_full, sample_names):
        if name in ADULTERATED_LABELS:
            label = "C"
        elif name.startswith("A") or name in EXTRA_ARABICA_LABELS:
            label = "A"
        elif name.startswith("R"):
            label = "R"
        else:
            continue
        X.append(spectrum)
        y.append(label)
        groups.append(name)

    return (
        np.array(X),
        np.array(y),
        np.array(groups),
        wavelengths[~removed],
        wavelengths[removed],
    )


__all__ = [
    "ADULTERATED_LABELS",
    "EXTRA_ARABICA_LABELS",
    "load_coffee_3classes",
    "ensure_parent_dir",
    "read_csv",
    "save_json",
    "load_json",
    "save_joblib",
    "load_joblib",
    "save_keras_model",
    "load_keras_model",
]
