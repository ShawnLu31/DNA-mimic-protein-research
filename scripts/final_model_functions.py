"""
model_pipeline.py
-----------------
Four reusable functions covering two workflows:

  A – Final model
      train_final_model()      train + save
      predict_final_model()    load + predict + metrics

  B – CV models (ensemble)
      train_cv_models()        train every fold + save
      predict_cv_models()      load all folds + ensemble + metrics
"""

from __future__ import annotations

import os
import re
from typing import Callable, Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from imblearn.pipeline import make_pipeline as make_pipeline_imb
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_safe_name(name: str) -> str:
    """Replace non-alphanumeric characters with underscores for safe filenames."""
    return re.sub(r"[^\w\-]", "_", name).strip("_")


def _prepare_feature_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Select features and normalize invalid numerics so the pipeline can impute safely."""
    X = df[feature_cols].copy()
    return X.replace([np.inf, -np.inf], np.nan)


def compute_precision_recall_at_k(
    df: pd.DataFrame,
    prob_col: str,
    label_col: str,
    k_values: list[int] = [10, 20, 50, 100],
) -> pd.DataFrame:
    """
    Compute Precision@K and Recall@K for screening/ranking tasks.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing prediction probabilities and labels.

    prob_col : str
        Column containing predicted probabilities.

    label_col : str
        Binary label column (1 = positive DNA mimic).

    k_values : sequence of int
        K cutoffs for evaluation.

    Returns
    -------
    pd.DataFrame
        Columns:
        - K
        - Precision@K
        - Recall@K
        - TP@K
        - Hit@K
    """

    # Sort by prediction probability
    sorted_df = (
        df.sort_values(prob_col, ascending=False)
        .reset_index(drop=True)
        .copy()
    )

    # Convert label to binary
    numeric_label = pd.to_numeric(
        sorted_df[label_col],
        errors="coerce"
    )

    sorted_df["_binary_label"] = (
        numeric_label == 1
    ).astype(int)

    total_positive = int(
        sorted_df["_binary_label"].sum()
    )

    records = []

    for k in k_values:

        k_eff = min(k, len(sorted_df))

        top_k = sorted_df.head(k_eff)

        tp = int(
            top_k["_binary_label"].sum()
        )

        precision = (
            tp / k_eff
            if k_eff > 0 else 0.0
        )

        recall = (
            tp / total_positive
            if total_positive > 0 else 0.0
        )

        hit = int(tp > 0)

        records.append({
            "K": k_eff,
            "Precision@K": precision,
            "Recall@K": recall,
            "TP@K": tp,
            "Hit@K": hit,
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# A-1: Train final model
# ---------------------------------------------------------------------------

def train_final_model(
    labeled_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model,
    feature_name: str,
    model_dir: str = "../models/model",
) -> str:
    """
    Train a final model on all labeled data and save it as a joblib bundle.

    Parameters
    ----------
    labeled_df : DataFrame with features and target_col
    feature_cols : list of feature column names to use
    target_col : name of the binary label column
    model : any sklearn-compatible classifier (will be cloned internally)
    feature_name : descriptive tag used in the saved filename
    model_dir : directory to save the model

    Returns
    -------
    model_path : absolute path to the saved .joblib file
    """
    os.makedirs(model_dir, exist_ok=True)

    model_name = make_safe_name(type(model).__name__)
    safe_feature_name = make_safe_name(feature_name)

    X_train = _prepare_feature_frame(labeled_df, feature_cols)
    y_train = labeled_df[target_col].values

    pipeline = make_pipeline_imb(
        StandardScaler(),
        clone(model),
    )
    pipeline.fit(X_train.values, y_train)

    model_path = os.path.join(
        model_dir,
        f"final_{model_name}_{safe_feature_name}.joblib",
    )
    joblib.dump(
        {"model": pipeline, "features": feature_cols, "target_col": target_col},
        model_path,
    )
    print(f"[final] model  → {model_path}")
    return model_path


# ---------------------------------------------------------------------------
# A-2: Predict with final model
# ---------------------------------------------------------------------------

def predict_final_model(
    unknown_df: pd.DataFrame,
    model_path: str,
    target_col: Optional[str] = None,
    output_dir: Optional[str] = None,
    k_values: list[int] = [10, 20, 50, 100],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load a saved final model and rank-predict on unknown_df.

    Parameters
    ----------
    unknown_df : DataFrame to predict on
    model_path : path to the .joblib bundle produced by train_final_model()
    target_col : label column name for Precision@K / Recall@K. If None,
                 falls back to the value stored in the bundle; pass an
                 explicit string to override.
    k_values : list of K values for Precision@K / Recall@K

    Returns
    -------
    pred_df : unknown_df ranked by final_prob (descending) with added columns
              [final_prob, final_rank]
    metrics_df : Precision@K / Recall@K table (empty DataFrame when the label
                 column is absent from unknown_df)
    """
    bundle = joblib.load(model_path)
    pipeline = bundle["model"]
    feature_cols = bundle["features"]
    label_col = target_col if target_col is not None else bundle.get("target_col")

    X_unknown = _prepare_feature_frame(unknown_df, feature_cols)
    probs = pipeline.predict_proba(X_unknown.values)[:, 1]

    pred_df = unknown_df.copy()
    pred_df["final_prob"] = probs
    pred_df = pred_df.sort_values("final_prob", ascending=False).reset_index(drop=True)
    pred_df["final_rank"] = range(1, len(pred_df) + 1)

    # Derive output paths from the model filename
    model_dir = os.path.dirname(model_path)
    stem = os.path.splitext(os.path.basename(model_path))[0]  # final_{model}_{feature}
    output_dir = output_dir if output_dir is not None else model_dir
    pred_path = os.path.join(output_dir, f"pred_{stem}_unknown_ranked.csv")
    metrics_path = os.path.join(output_dir, f"metrics_{stem}_precision_recall.csv")

    pred_df.to_csv(pred_path, index=False)
    print(f"[final] ranked → {pred_path}")

    metrics_df = pd.DataFrame()
    if label_col and label_col in pred_df.columns:
        metrics_df = compute_precision_recall_at_k(
            pred_df, "final_prob", label_col, list(k_values)
        )
        metrics_df.to_csv(metrics_path, index=False)
        print(f"[final] metrics→ {metrics_path}")
        print(metrics_df.to_string(index=False))

    return pred_df, metrics_df


# ---------------------------------------------------------------------------
# B-1: Train CV fold models
# ---------------------------------------------------------------------------

def train_cv_models(
    labeled_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model,
    feature_name: str,
    select_features: Optional[Callable] = None,
    cv_model_dir: str = "../models/cv_model",
    n_splits: int = 5,
    n_repeats: int = 20,
    random_state: int = 42,
) -> str:
    """
    Train one model per CV fold with RepeatedStratifiedKFold, optionally doing
    per-fold feature selection, and save every fold as a joblib bundle.

    Parameters
    ----------
    labeled_df : DataFrame with features and target_col
    feature_cols : full candidate feature list
    target_col : name of the binary label column
    model : any sklearn-compatible classifier (will be cloned internally)
    feature_name : descriptive tag used in saved filenames
    select_features : optional callable  select_features(X_df, y) -> list[str]
                      run inside each fold; falls back to feature_cols on
                      failure or empty result
    cv_model_dir : directory to save fold models
    n_splits : number of CV splits
    n_repeats : number of CV repeats
    random_state : RNG seed for RepeatedStratifiedKFold

    Returns
    -------
    fold_paths : list of paths to the saved fold .joblib bundles (sorted)
    """
    os.makedirs(cv_model_dir, exist_ok=True)

    model_name = make_safe_name(type(model).__name__)
    safe_feature_name = make_safe_name(feature_name)

    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )

    X_all = _prepare_feature_frame(labeled_df, feature_cols)   # keep as DataFrame for feature selection
    y_all = labeled_df[target_col].values

    total_folds = n_splits * n_repeats

    for fold_id, (train_idx, _) in enumerate(rskf.split(X_all, y_all)):
        X_train = X_all.iloc[train_idx]
        y_train = y_all[train_idx]

        # --- Optional per-fold feature selection ---
        selected_features: list[str] = feature_cols
        if select_features is not None:
            try:
                result = select_features(X_train, y_train)
                if result and len(result) > 0:
                    selected_features = list(result)
            except Exception as exc:
                print(
                    f"[cv fold {fold_id:03d}] select_features failed "
                    f"({exc}); falling back to all feature_cols."
                )

        pipeline = make_pipeline_imb(
            StandardScaler(),
            clone(model),
        )
        pipeline.fit(X_train[selected_features].values, y_train)

        fold_path = os.path.join(
            cv_model_dir,
            f"cv_{model_name}_{safe_feature_name}_fold_{fold_id:03d}.joblib",
        )
        joblib.dump(
            {
                "model": pipeline,
                "selected_features": selected_features,
                "fold_id": fold_id,
            },
            fold_path,
        )

        if (fold_id + 1) % n_splits == 0:
            repeat = (fold_id + 1) // n_splits
            print(f"  repeat {repeat:3d}/{n_repeats} done  ({fold_id + 1}/{total_folds} folds)")

    return cv_model_dir


# ---------------------------------------------------------------------------
# B-2: Predict with CV ensemble
# ---------------------------------------------------------------------------

def predict_cv_models(
    unknown_df: pd.DataFrame,
    fold_folder_path: list[str],
    target_col: Optional[str] = None,
    output_dir: Optional[str] = None,
    k_values: list[int] = [10, 20, 50, 100],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load all fold models, ensemble their probabilities on unknown_df, and
    compute Precision@K / Recall@K.

    Parameters
    ----------
    unknown_df : DataFrame to predict on
    fold_folder_path : path to the folder containing fold .joblib files
    target_col : label column name for Precision@K / Recall@K; optional
    output_dir : directory for output CSVs; defaults to the directory of
                 fold_folder_path
    k_values : list of K values for Precision@K / Recall@K

    Returns
    -------
    pred_df : unknown_df ranked by cv_mean_prob (descending) with added columns
              [cv_mean_prob, cv_std_prob, cv_rank]
    metrics_df : Precision@K / Recall@K table (empty DataFrame when the label
                 column is absent from unknown_df)
    """
    if not fold_folder_path:
        raise ValueError("fold_folder_path is empty – no models to predict with.")

    save_dir = output_dir if output_dir is not None else fold_folder_path

    # Collect all fold model files from the folder
    fold_files = sorted([
        os.path.join(fold_folder_path, f) 
        for f in os.listdir(fold_folder_path) 
        if f.endswith('.joblib')
    ])

    if not fold_files:
        raise ValueError(f"No .joblib files found in {fold_folder_path}")

    # Derive a shared prefix from the first fold filename: strip _fold_NNN
    first_stem = os.path.splitext(os.path.basename(fold_files[0]))[0]
    prefix = re.sub(r"_fold_\d+$", "", first_stem)

    all_probs: list[np.ndarray] = []
    for fold_path in fold_files:
        bundle = joblib.load(fold_path)
        pipeline = bundle["model"]
        selected_features = bundle["selected_features"]
        X_unknown = _prepare_feature_frame(unknown_df, selected_features)
        fold_probs = pipeline.predict_proba(X_unknown.values)[:, 1]
        all_probs.append(fold_probs)

    prob_matrix = np.array(all_probs)          # (n_folds, n_unknown)
    cv_mean_prob = prob_matrix.mean(axis=0)
    cv_std_prob = prob_matrix.std(axis=0)

    pred_df = unknown_df.copy()
    pred_df["cv_mean_prob"] = cv_mean_prob
    pred_df["cv_std_prob"] = cv_std_prob
    pred_df = pred_df.sort_values("cv_mean_prob", ascending=False).reset_index(drop=True)
    pred_df["cv_rank"] = range(1, len(pred_df) + 1)

    pred_path = os.path.join(save_dir, f"pred_{prefix}_unknown_ranked.csv")
    metrics_path = os.path.join(save_dir, f"metrics_{prefix}_precision_recall.csv")

    pred_df.to_csv(pred_path, index=False)
    print(f"[cv] ranked  → {pred_path}")

    metrics_df = pd.DataFrame()
    if target_col and target_col in pred_df.columns:
        metrics_df = compute_precision_recall_at_k(
            pred_df, "cv_mean_prob", target_col, list(k_values)
        )
        metrics_df.to_csv(metrics_path, index=False)
        print(f"[cv] metrics → {metrics_path}")
        print(metrics_df.to_string(index=False))

    return pred_df, metrics_df


# ---------------------------------------------------------------------------
# C: Leave-some-known-mimic-out screening
# ---------------------------------------------------------------------------

def _predict_positive_probability(pipeline, X: np.ndarray) -> np.ndarray:
    """Return positive-class probability; fall back to decision_function if needed."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]

    if hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))

    raise AttributeError("Model pipeline must implement predict_proba or decision_function.")


def _select_screening_features(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    select_features: Optional[Callable] = None,
) -> list[str]:
    """Run optional feature selection on the train split with fallback to all features."""
    selected_features = list(feature_cols)

    if select_features is None:
        return selected_features

    try:
        result = select_features(X_train, y_train)
        if result and len(result) > 0:
            selected_features = list(result)
    except Exception as exc:
        print(f"[screening] select_features failed ({exc}); falling back to all feature_cols.")

    return selected_features


def _build_screening_metric_row(
    iteration: int,
    ranking_df: pd.DataFrame,
    held_out_summary_df: pd.DataFrame,
    target_col: str,
    k_values: list[int],
) -> dict:
    """Flatten Precision@K / Recall@K metrics for one iteration into a single row."""
    pr_df = compute_precision_recall_at_k(
        ranking_df,
        prob_col="probability",
        label_col=target_col,
        k_values=k_values,
    )

    metric_row = {"iteration": iteration}
    for _, row in pr_df.iterrows():
        k = int(row["K"])
        metric_row[f"Recall@{k}"] = float(row["Recall@K"])
        metric_row[f"Precision@{k}"] = float(row["Precision@K"])
        metric_row[f"Hit@{k}"] = float(row["Hit@K"])

    for k in k_values:
        metric_row.setdefault(f"Recall@{k}", 0.0)
        metric_row.setdefault(f"Precision@{k}", 0.0)
        metric_row.setdefault(f"Hit@{k}", 0.0)

    heldout_ranks = held_out_summary_df["rank"].astype(float)
    metric_row["mean_rank"] = float(heldout_ranks.mean())
    metric_row["median_rank"] = float(heldout_ranks.median())
    metric_row["min_rank"] = float(heldout_ranks.min())
    metric_row["max_rank"] = float(heldout_ranks.max())

    return metric_row


def _aggregate_metric_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Return mean/std summary for numeric metric columns."""
    if metrics_df.empty:
        return pd.DataFrame(columns=["metric", "mean", "std"])

    metric_cols = [col for col in metrics_df.columns if col != "iteration"]
    records = []
    for col in metric_cols:
        records.append(
            {
                "metric": col,
                "mean": float(metrics_df[col].mean()),
                "std": float(metrics_df[col].std(ddof=0)),
            }
        )

    return pd.DataFrame(records)


def run_screening_iteration(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model,
    iteration: int,
    held_out_size: int = 1,
    random_state: Optional[int] = None,
    select_features: Optional[Callable] = None,
    model_dir: str = "../models/screening_models",
    k_values: list[int] = [10, 20, 50, 100],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """
    Run one leave-some-known-mimic-out screening iteration.

    Returns
    -------
    ranking_df : screening pool ranking with columns
                 [iteration, protein_id, probability, rank, label]
    held_out_df : held-out mimic ranking summary with columns
                  [iteration, protein_id, rank, probability]
    metrics_df : one-row metrics dataframe for this iteration
    model_path : path to the saved iteration model
    """
    os.makedirs(model_dir, exist_ok=True)

    known_positive_df = df[df[target_col] == 1].copy()
    known_negative_df = df[df[target_col] == 0].copy()
    unknown_df = df[df[target_col] == -1].copy()
    
    if held_out_size <= 0:
        raise ValueError("held_out_size must be > 0.")

    if len(known_positive_df) <= held_out_size:
        raise ValueError(
            "Not enough known positive proteins for held-out split: "
            f"n_positive={len(known_positive_df)}, held_out_size={held_out_size}."
        )

    rng = np.random.default_rng(random_state)
    held_out_indices = rng.choice(known_positive_df.index.to_numpy(), size=held_out_size, replace=False)
    held_out_df = known_positive_df.loc[held_out_indices].copy()
    train_positive_df = known_positive_df.drop(index=held_out_indices).copy()

    train_df = pd.concat([train_positive_df, known_negative_df], axis=0, ignore_index=False)
    train_df = train_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    screening_df = pd.concat([held_out_df, known_negative_df, unknown_df], axis=0, ignore_index=False).copy()
    screening_df = screening_df.reset_index(drop=True)

    X_train = _prepare_feature_frame(train_df, feature_cols)
    y_train = pd.to_numeric(train_df[target_col], errors="raise").astype(int).to_numpy()
    selected_features = _select_screening_features(
        X_train,
        y_train,
        feature_cols,
        select_features=select_features,
    )

    pipeline = make_pipeline_imb(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        clone(model),
    )
    X_train_selected = _prepare_feature_frame(train_df, selected_features)
    pipeline.fit(X_train_selected.values, y_train)

    model_name = make_safe_name(type(model).__name__)
    model_path = os.path.join(model_dir, f"screening_{model_name}_iter_{iteration:03d}.joblib")
    joblib.dump(
        {
            "model": pipeline,
            "selected_features": selected_features,
            "held_out_proteins": held_out_df["protein_id"].tolist(),
            "screening_pool_type": "held_out + known_negative + unknown",
        },
        model_path,
    )

    probabilities = _predict_positive_probability(
        pipeline,
        _prepare_feature_frame(screening_df, selected_features).values,
    )

    ranking_df = pd.DataFrame(
        {
            "iteration": iteration,
            "protein_id": screening_df["protein_id"].values,
            "probability": probabilities,
            "label": screening_df[target_col].values,
        }
    )
    ranking_df = ranking_df.sort_values("probability", ascending=False).reset_index(drop=True)
    ranking_df["rank"] = np.arange(1, len(ranking_df) + 1)

    held_out_summary_df = ranking_df[ranking_df["protein_id"].isin(held_out_df["protein_id"])].copy()
    held_out_summary_df = held_out_summary_df[["iteration", "protein_id", "rank", "probability"]]
    held_out_summary_df = held_out_summary_df.sort_values(["iteration", "rank"]).reset_index(drop=True)

    metric_row = _build_screening_metric_row(
        iteration=iteration,
        ranking_df=ranking_df.rename(columns={"label": target_col}),
        held_out_summary_df=held_out_summary_df,
        target_col=target_col,
        k_values=k_values,
    )
    metrics_df = pd.DataFrame([metric_row])

    ranking_df = ranking_df[["iteration", "protein_id", "probability", "rank", "label"]]
    return ranking_df, held_out_summary_df, metrics_df, model_path


def run_leave_some_known_mimic_out_screening(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model,
    held_out_size: int = 1,
    n_iterations: int = 50,
    random_state: int = 42,
    select_features: Optional[Callable] = None,
    output_dir: str = "../screening_results",
    model_dir: str = "../models/screening_models",
    k_values: list[int] = [10, 20, 50, 100],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Repeated leave-some-known-mimic-out screening experiment.

    Returns
    -------
    rankings_df : detailed ranking dataframe
    held_out_summary_df : held-out mimic ranking summary
    metrics_df : per-iteration metrics dataframe
    aggregated_summary_df : mean/std summary of all metric columns
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    required_cols = set(feature_cols + [target_col, "protein_id"])
    missing_cols = sorted(required_cols.difference(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    working_df = df.copy()
    working_df = working_df[["protein_id", target_col] + feature_cols].copy()

    model_name = make_safe_name(type(model).__name__)
    all_rankings = []
    all_held_out = []
    all_metrics = []

    for iteration in range(n_iterations):
        iteration_seed = random_state + iteration
        ranking_df, held_out_df, metrics_df, model_path = run_screening_iteration(
            df=working_df,
            feature_cols=feature_cols,
            target_col=target_col,
            model=model,
            iteration=iteration,
            held_out_size=held_out_size,
            random_state=iteration_seed,
            select_features=select_features,
            model_dir=model_dir,
            k_values=k_values,
        )

        all_rankings.append(ranking_df)
        all_held_out.append(held_out_df)
        all_metrics.append(metrics_df)

        # print(
        #     f"[screening] iteration {iteration + 1:03d}/{n_iterations:03d} "
        #     f"saved model -> {model_path}"
        # )

    rankings_df = pd.concat(all_rankings, ignore_index=True)
    held_out_summary_df = pd.concat(all_held_out, ignore_index=True)
    metrics_df = pd.concat(all_metrics, ignore_index=True)
    aggregated_summary_df = _aggregate_metric_summary(metrics_df)

    rankings_df = rankings_df.sort_values(["iteration", "rank", "protein_id"]).reset_index(drop=True)
    held_out_summary_df = held_out_summary_df.sort_values(["iteration", "rank", "protein_id"]).reset_index(drop=True)
    metrics_df = metrics_df.sort_values("iteration").reset_index(drop=True)
    aggregated_summary_df = aggregated_summary_df.sort_values("metric").reset_index(drop=True)

    rankings_df = rankings_df.round({"probability": 6})
    held_out_summary_df = held_out_summary_df.round({"probability": 6})
    metrics_df = metrics_df.round(6)
    aggregated_summary_df = aggregated_summary_df.round(6)

    rankings_path = os.path.join(output_dir, f"screening_rankings_{model_name}.csv")
    heldout_summary_path = os.path.join(output_dir, f"screening_heldout_summary_{model_name}.csv")
    metrics_path = os.path.join(output_dir, f"screening_metrics_{model_name}.csv")
    summary_path = os.path.join(output_dir, f"screening_summary_{model_name}.csv")

    rankings_df.to_csv(rankings_path, index=False)
    held_out_summary_df.to_csv(heldout_summary_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    aggregated_summary_df.to_csv(summary_path, index=False)

    print(f"[screening] rankings → {rankings_path}")
    print(f"[screening] heldout → {heldout_summary_path}")
    print(f"[screening] metrics  → {metrics_path}")
    print(f"[screening] summary  → {summary_path}")

    return rankings_df, held_out_summary_df, metrics_df, aggregated_summary_df
