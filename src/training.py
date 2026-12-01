"""Funcoes de treino e comparacao de modelos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# numpy is imported locally where needed to avoid import-time dependency failures
# Defer sklearn imports to function scope to avoid import-time failures

from src.evaluation import (
    build_pipeline_summary,
    classification_metrics,
    plot_ranking,
    save_confusion_matrix_plot,
    save_consolidated_summary,
    save_pipeline_summary,
)


def build_pipeline(preprocess_steps, model):
    from sklearn.pipeline import Pipeline

    return Pipeline([
        *preprocess_steps,
        ("model", model),
    ])


def evaluate_pipeline(pipe, X, y, cv, groups=None, scoring: str = "accuracy"):
    from sklearn.model_selection import cross_val_predict, cross_val_score

    if groups is None:
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring)
        y_pred = cross_val_predict(pipe, X, y, cv=cv)
    else:
        scores = cross_val_score(pipe, X, y, cv=cv, groups=groups, scoring=scoring)
        y_pred = cross_val_predict(pipe, X, y, cv=cv, groups=groups)

    return scores, y_pred


def save_trained_pipeline(pipe, output_path: str | Path):
    try:
        import joblib
    except Exception:
        raise ImportError("joblib is required to save trained pipelines. Install with `pip install joblib`.")

    joblib.dump(pipe, output_path)
    return output_path


def run_experiment(
    X,
    y,
    preprocessamentos: dict[str, list[tuple[str, Any]]],
    modelos: dict[str, Any],
    cv,
    output_models_dir: str | Path,
    output_plots_dir: str | Path,
    laser: int,
    labels,
    experiment_name: str,
    display_labels,
    groups=None,
    summary_filename: str = "all_pipelines_summary.json",
    ranking_filename: str = "ranking_final.png",
):
    output_models_dir = Path(output_models_dir)
    output_plots_dir = Path(output_plots_dir)
    output_models_dir.mkdir(parents=True, exist_ok=True)
    output_plots_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, float] = {}
    pipeline_summaries: list[dict[str, Any]] = []

    for prep_name, prep_steps in preprocessamentos.items():
        for model_name, model in modelos.items():
            pipeline_name = f"{prep_name}_{model_name}"
            pipe = build_pipeline(prep_steps, model)

            try:
                scores, y_pred = evaluate_pipeline(pipe, X, y, cv, groups=groups)
            except Exception:
                continue

            mean_acc = float(scores.mean())
            std_acc = float(scores.std())
            results[pipeline_name] = mean_acc

            try:
                pipe.fit(X, y)
                save_trained_pipeline(pipe, output_models_dir / f"{pipeline_name}.joblib")
            except Exception:
                pass

            try:
                save_confusion_matrix_plot(
                    y,
                    y_pred,
                    output_plots_dir / f"{pipeline_name}_cm.png",
                    f"Matriz de Confusão - {pipeline_name}",
                    display_labels=display_labels,
                )
            except Exception:
                pass

            pipeline_summaries.append(
                build_pipeline_summary(
                    pipeline_name,
                    scores,
                    mean_acc,
                    std_acc,
                    laser,
                    labels,
                    cv.get_n_splits(groups=groups) if groups is not None else cv.get_n_splits(),
                )
            )

    summary_path = output_plots_dir / summary_filename
    save_consolidated_summary(
        summary_path,
        experiment_name,
        laser,
        labels,
        cv.get_n_splits(groups=groups) if groups is not None else cv.get_n_splits(),
        pipeline_summaries,
    )

    ranking_path = output_plots_dir / ranking_filename
    plot_ranking(
        results,
        ranking_path,
        title=f"Comparacao dos Pipelines - Laser {laser}",
    )

    return {
        "results": results,
        "pipeline_summaries": pipeline_summaries,
        "summary_path": summary_path,
        "ranking_path": ranking_path,
    }


# ---------------------------------------------------------------------------
# Validacao cruzada aninhada (nested cross-validation)
# ---------------------------------------------------------------------------
#
# Laco externo: estima o desempenho (media e desvio padrao entre os folds).
# Laco interno: GridSearchCV que escolhe os hiperparametros usando SOMENTE as
# amostras de treino do fold externo. Os dois lacos separam por grupo
# (amostra fisica), entao nenhum espectro de uma mesma amostra fica dividido
# entre treino e validacao.


def build_param_grid(pipe, model_grid=None, preprocess_grids=None) -> dict[str, list]:
    """Monta a grade do GridSearchCV no formato do Pipeline.

    model_grid: {"n_components": [5, 10]} -> {"model__n_components": [5, 10]}.
    Chaves que ja contem "__" sao mantidas como estao.
    preprocess_grids: {"savgol": {"window_length": [5, 11]}} so e aplicado
    quando o pipeline possui uma etapa com esse nome.
    """
    grid: dict[str, list] = {}
    for key, values in (model_grid or {}).items():
        full_key = key if "__" in key else f"model__{key}"
        grid[full_key] = list(values)

    if preprocess_grids:
        step_names = {name for name, _ in pipe.steps}
        for step, params in preprocess_grids.items():
            if step not in step_names:
                continue
            for key, values in params.items():
                grid[f"{step}__{key}"] = list(values)

    return grid


def nested_cv_pipeline(
    pipe,
    param_grid: dict[str, list],
    X,
    y,
    groups,
    outer_cv,
    inner_cv,
    n_jobs: int | None = -1,
    scoring: str = "accuracy",
):
    """Executa a validacao cruzada aninhada de um pipeline.

    Cada pipeline e treinado uma unica vez por fold externo (com os melhores
    hiperparametros do laco interno), e as mesmas predicoes sao usadas para
    a acuracia do fold e para a matriz de confusao.
    """
    import numpy as np
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import GridSearchCV

    y = np.asarray(y)
    groups = np.asarray(groups)
    y_pred = np.empty(len(y), dtype=y.dtype)
    folds: list[dict[str, Any]] = []

    for fold_number, (train_idx, val_idx) in enumerate(
        outer_cv.split(X, y, groups), start=1
    ):
        if param_grid:
            search = GridSearchCV(
                clone(pipe),
                param_grid,
                cv=inner_cv,
                scoring=scoring,
                n_jobs=n_jobs,
                refit=True,
            )
            search.fit(X[train_idx], y[train_idx], groups=groups[train_idx])
            estimator = search.best_estimator_
            best_params = dict(search.best_params_)
            inner_best = float(search.best_score_)
            inner_results = [
                {
                    "params": dict(params),
                    "mean_inner_accuracy": float(mean),
                    "std_inner_accuracy": float(std),
                }
                for params, mean, std in zip(
                    search.cv_results_["params"],
                    search.cv_results_["mean_test_score"],
                    search.cv_results_["std_test_score"],
                )
            ]
        else:
            estimator = clone(pipe).fit(X[train_idx], y[train_idx])
            best_params, inner_best, inner_results = {}, None, []

        fold_pred = estimator.predict(X[val_idx])
        y_pred[val_idx] = fold_pred

        folds.append(
            {
                "fold": fold_number,
                "accuracy": float(accuracy_score(y[val_idx], fold_pred)),
                "best_params": best_params,
                "inner_best_accuracy": inner_best,
                "inner_results": inner_results,
                "validation_groups": sorted(np.unique(groups[val_idx]).tolist()),
            }
        )

    scores = np.array([fold["accuracy"] for fold in folds])
    return scores, y_pred, folds


def run_nested_experiment(
    X,
    y,
    groups,
    preprocessamentos: dict[str, list[tuple[str, Any]]],
    modelos: dict[str, Any],
    param_grids: dict[str, dict[str, list]],
    outer_cv,
    inner_cv,
    output_dir: str | Path,
    laser: int,
    labels,
    display_labels,
    experiment_name: str,
    preprocess_grids: dict[str, dict[str, list]] | None = None,
    skip_combinations: set[tuple[str, str]] | None = None,
    n_jobs: int | None = -1,
    summary_filename: str = "nested_cv_summary.json",
    ranking_filename: str = "nested_cv_ranking.png",
    resume: bool = True,
):
    """Roda a validacao aninhada para todas as combinacoes pre-processamento x modelo.

    O resumo JSON e salvo apos cada pipeline. Com resume=True, pipelines que ja
    estao no JSON sao pulados, entao uma execucao interrompida pode continuar
    de onde parou.
    """
    import json
    import time

    import numpy as np
    from sklearn.base import clone

    from src.utils import load_json, save_json

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / summary_filename
    skip_combinations = skip_combinations or set()

    n_outer = outer_cv.get_n_splits()
    n_inner = inner_cv.get_n_splits()

    # Configuracao que precisa ser identica para retomar uma execucao anterior.
    config = json.loads(
        json.dumps(
            {
                "outer_n_splits": n_outer,
                "inner_n_splits": n_inner,
                "param_grids": param_grids,
                "preprocess_grids": preprocess_grids or {},
                "data_shape": [int(s) for s in np.shape(X)],
                "class_counts": {
                    str(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))
                },
            }
        )
    )

    pipeline_summaries: list[dict[str, Any]] = []
    if resume and summary_path.exists():
        saved = load_json(summary_path)
        diff = [key for key, value in config.items() if saved.get(key) != value]
        if diff:
            raise ValueError(
                f"{summary_path} foi gerado com outra configuracao (difere em: {diff}). "
                "Apague esse arquivo ou use resume=False para recomecar do zero."
            )
        pipeline_summaries = saved.get("pipelines", [])
    done = {summary["pipeline"] for summary in pipeline_summaries}

    def _save():
        save_json(
            summary_path,
            {
                "experiment": experiment_name,
                "laser": laser,
                "labels": [str(label) for label in labels],
                **config,
                "skipped_combinations": sorted(
                    f"{prep}_{model}" for prep, model in skip_combinations
                ),
                "std_note": "std_accuracy usa ddof=0 (np.std); std_accuracy_ddof1 usa ddof=1",
                "pipelines": pipeline_summaries,
            },
        )

    for prep_name, prep_steps in preprocessamentos.items():
        for model_name, model in modelos.items():
            pipeline_name = f"{prep_name}_{model_name}"
            if (prep_name, model_name) in skip_combinations:
                print(f"[pulado] {pipeline_name} (combinacao redundante)")
                continue
            if pipeline_name in done:
                print(f"[ja feito] {pipeline_name}")
                continue

            pipe = build_pipeline([(n, clone(s)) for n, s in prep_steps], clone(model))
            grid = build_param_grid(pipe, param_grids.get(model_name), preprocess_grids)

            start = time.time()
            scores, y_pred, folds = nested_cv_pipeline(
                pipe, grid, X, y, groups, outer_cv, inner_cv, n_jobs=n_jobs
            )
            elapsed = time.time() - start

            save_confusion_matrix_plot(
                y,
                y_pred,
                output_dir / f"{pipeline_name}_nested_cm.png",
                f"Matriz de Confusao (CV aninhada) - {pipeline_name}",
                display_labels=display_labels,
            )

            summary = {
                "pipeline": pipeline_name,
                "preprocessing": prep_name,
                "model": model_name,
                "param_grid": grid,
                "accuracy_scores": scores.tolist(),
                "mean_accuracy": float(scores.mean()),
                "std_accuracy": float(scores.std()),
                "std_accuracy_ddof1": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
                "best_params_per_fold": [fold["best_params"] for fold in folds],
                # Metricas calculadas uma unica vez, juntando as predicoes dos
                # folds externos (cada espectro e predito uma vez, como validacao).
                "pooled_cv_metrics": classification_metrics(
                    y, y_pred, labels, display_labels
                ),
                "folds": folds,
                "elapsed_seconds": round(elapsed, 1),
            }
            pipeline_summaries.append(summary)
            _save()

            chosen = "; ".join(
                ", ".join(f"{k.split('__')[-1]}={v}" for k, v in fold["best_params"].items())
                or "-"
                for fold in folds
            )
            print(
                f"{pipeline_name}: {scores.mean():.4f} +/- {scores.std():.4f} "
                f"| escolhidos por fold: {chosen} | {elapsed / 60:.1f} min"
            )

    _save()
    results = {s["pipeline"]: s["mean_accuracy"] for s in pipeline_summaries}
    ranking_path = output_dir / ranking_filename
    plot_ranking(
        results,
        ranking_path,
        title=f"CV aninhada - Laser {laser}",
    )

    return {
        "results": results,
        "pipeline_summaries": pipeline_summaries,
        "summary_path": summary_path,
        "ranking_path": ranking_path,
    }


def nested_summary_table(pipeline_summaries: list[dict[str, Any]]):
    """Tabela (DataFrame) com media, desvio padrao e hiperparametros escolhidos por fold."""
    import pandas as pd

    rows = []
    for summary in pipeline_summaries:
        row = {
            "pipeline": summary["pipeline"],
            "pre_processamento": summary["preprocessing"],
            "modelo": summary["model"],
            "media": summary["mean_accuracy"],
            "desvio_padrao": summary["std_accuracy"],
            "acuracia_balanceada": summary.get("pooled_cv_metrics", {}).get(
                "balanced_accuracy"
            ),
        }
        for fold in summary["folds"]:
            params = fold["best_params"]
            row[f"fold{fold['fold']}_acc"] = fold["accuracy"]
            row[f"fold{fold['fold']}_params"] = (
                ", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items()) or "-"
            )
        rows.append(row)

    return pd.DataFrame(rows).sort_values("media", ascending=False).reset_index(drop=True)


def fit_final_model(
    pipe,
    param_grid: dict[str, list],
    X_dev,
    y_dev,
    groups_dev,
    X_test,
    y_test,
    cv,
    n_jobs: int | None = -1,
):
    """Escolhe os hiperparametros com GridSearchCV em todo o conjunto de
    desenvolvimento, retreina e avalia no teste final (amostras reservadas)."""
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import GridSearchCV

    if param_grid:
        search = GridSearchCV(
            clone(pipe), param_grid, cv=cv, scoring="accuracy", n_jobs=n_jobs, refit=True
        )
        search.fit(X_dev, y_dev, groups=groups_dev)
        model = search.best_estimator_
        best_params, cv_best = dict(search.best_params_), float(search.best_score_)
    else:
        model = clone(pipe).fit(X_dev, y_dev)
        best_params, cv_best = {}, None

    y_pred = model.predict(X_test)
    return {
        "model": model,
        "best_params": best_params,
        "cv_best_accuracy": cv_best,
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "y_pred": y_pred,
    }


__all__ = [
    "build_param_grid",
    "build_pipeline",
    "evaluate_pipeline",
    "fit_final_model",
    "nested_cv_pipeline",
    "nested_summary_table",
    "run_experiment",
    "run_nested_experiment",
    "save_trained_pipeline",
]