"""Funcoes de avaliacao, metricas e artefatos visuais."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable




def classification_metrics(y_true, y_pred, labels, display_labels=None) -> dict[str, Any]:
    """Acuracia, acuracia balanceada e precisao/sensibilidade/F1 por classe.

    Sensibilidade (recall) = acertos da classe / total real da classe.
    Precisao = acertos da classe / total predito como a classe.
    Acuracia balanceada = media das sensibilidades das classes.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        precision_recall_fscore_support,
    )

    labels = [str(label) for label in labels]
    names = list(display_labels) if display_labels is not None else labels
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {
            name: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
            for name, p, r, f, s in zip(names, precision, recall, f1, support)
        },
    }


def per_class_table(metrics: dict[str, Any]):
    """DataFrame com precisao, sensibilidade, F1 e suporte de cada classe."""
    import pandas as pd

    table = pd.DataFrame(metrics["per_class"]).T
    table = table.rename(
        columns={
            "precision": "precisao",
            "recall": "sensibilidade",
            "f1": "f1",
            "support": "n_espectros",
        }
    )
    table["n_espectros"] = table["n_espectros"].astype(int)
    return table


def compute_confusion_matrix(y_true, y_pred):
    from sklearn.metrics import confusion_matrix

    return confusion_matrix(y_true, y_pred)


def save_confusion_matrix_plot(
    y_true,
    y_pred,
    output_path: str | Path,
    title: str,
    display_labels: Iterable[str],
):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    cm = compute_confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(display_labels))

    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax)
    plt.title(title)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return output_path


def build_pipeline_summary(
    pipeline_name: str,
    scores: np.ndarray,
    mean_accuracy: float,
    std_accuracy: float,
    laser: int,
    labels: Iterable[str],
    n_splits: int,
) -> dict[str, Any]:
    return {
        "pipeline": pipeline_name,
        "laser": laser,
        "labels": [str(label) for label in labels],
        "n_splits": n_splits,
        "accuracy_scores": [float(score) for score in scores],
        "mean_accuracy": float(mean_accuracy),
        "std_accuracy": float(std_accuracy),
    }


def save_pipeline_summary(output_path: str | Path, summary: dict[str, Any]):
    from src.utils import save_pipeline_summary_json

    return save_pipeline_summary_json(output_path, summary)


def save_consolidated_summary(
    output_path: str | Path,
    experiment: str,
    laser: int,
    labels: Iterable[str],
    n_splits: int,
    pipeline_summaries: list[dict[str, Any]],
):
    summary = {
        "experiment": experiment,
        "laser": laser,
        "labels": [str(label) for label in labels],
        "n_splits": n_splits,
        "pipelines": pipeline_summaries,
    }
    from src.utils import save_pipeline_summary_json

    return save_pipeline_summary_json(output_path, summary)


def plot_ranking(
    results: dict[str, float],
    output_path: str | Path,
    title: str,
    xlabel: str = "Pipeline",
    ylabel: str = "Accuracy",
):
    if not results:
        return None

    import matplotlib.pyplot as plt

    names = list(results.keys())
    values = list(results.values())

    plt.figure(figsize=(14, 6))
    bars = plt.bar(names, values)
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    plt.title(title)
    plt.ylim(0, 1)
    plt.xticks(rotation=45, ha="right")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.01,
            f"{height:.3f}",
            ha="center",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path


__all__ = [
    "build_pipeline_summary",
    "classification_metrics",
    "compute_confusion_matrix",
    "per_class_table",
    "plot_ranking",
    "save_confusion_matrix_plot",
    "save_consolidated_summary",
    "save_pipeline_summary",
]