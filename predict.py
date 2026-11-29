  """Reads test.csv and writes predictions.csv (project_id, hours_spent).

Uses model_bundle.joblib if it loads and works. Otherwise it retrains
from train.csv with the same four models and equal weights.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from pipeline_utils import EXCLUDED_COLS, HOURS_CAP, DualViewPipeline, get_fold_models

MODEL_PATH = "model_bundle.joblib"
MODEL_NAMES = [name for name, _, _ in get_fold_models(1)]


def predict_one(view_type, model, views):
    X_tree, X_hgb, X_qt = views
    if view_type == "tree":
        return model.predict(X_tree.to_numpy())
    if view_type == "hgb":
        return model.predict(X_hgb)
    return model.predict(X_qt.to_numpy())


def predict_with_bundle(bundle, test_df):
    if list(bundle["model_names"]) != MODEL_NAMES:
        raise ValueError(
            f"saved models {list(bundle['model_names'])} don't match {MODEL_NAMES}. "
            "Run train.py again."
        )
    views = bundle["pipe"].transform(test_df[bundle["raw_cols"]])
    pred_log = np.zeros(len(test_df))
    for name, weight in zip(MODEL_NAMES, bundle["weights"]):
        copies = bundle["trained"][name]
        average = sum(predict_one(v, m, views) for v, m in copies) / len(copies)
        pred_log += weight * average

    pred_log = np.clip(pred_log, bundle["log_y_min"], bundle["log_y_max"])
    return np.expm1(pred_log).clip(bundle["hours_min"], HOURS_CAP)


def fit_one(view_type, model, views, y):
    X_tree, X_hgb, X_qt = views
    if view_type == "tree":
        model.fit(X_tree.to_numpy(), y)
    elif view_type == "hgb":
        model.fit(X_hgb, y)
    else:
        model.fit(X_qt.to_numpy(), y)


def retrain_and_predict(train_df, test_df, n_splits=5):
    hours = train_df["hours_spent"].to_numpy(dtype=float)
    log_y = np.log1p(hours)
    raw_cols = [
        c for c in test_df.columns
        if c in train_df.columns
        and c not in EXCLUDED_COLS
        and not c.endswith("_hours")
        and not c.endswith("_bucket")
    ]

    pred_log = np.zeros(len(test_df))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=1)
    for fold, (tr_idx, _) in enumerate(folds.split(train_df)):
        pipe = DualViewPipeline(imp_threshold=0.0008)
        train_views = pipe.fit_transform(
            train_df[raw_cols].iloc[tr_idx].reset_index(drop=True),
            log_y[tr_idx],
            seed=42 + fold,
        )
        test_views = pipe.transform(test_df[raw_cols])
        for _, view_type, model in get_fold_models(42 + fold):
            fit_one(view_type, model, train_views, log_y[tr_idx])
            pred_log += predict_one(view_type, model, test_views)
        print(f"  fold {fold + 1}/{n_splits} done", flush=True)

    pred_log /= n_splits * len(MODEL_NAMES)  # equal weights
    pred_log = np.clip(pred_log, log_y.min(), log_y.max())
    return np.expm1(pred_log).clip(hours.min(), HOURS_CAP)


def main():
    test_df = pd.read_csv("test.csv")

    try:
        preds = predict_with_bundle(joblib.load(MODEL_PATH), test_df)
        print(f"Loaded {MODEL_PATH}")
    except Exception as error:
        print(f"Fallback: training from train.csv ({type(error).__name__}: {error})")
        preds = retrain_and_predict(pd.read_csv("train.csv"), test_df)

    if not np.isfinite(preds).all():
        raise ValueError("predictions contain missing or infinite values")

    out = pd.DataFrame(
        {"project_id": test_df["project_id"], "hours_spent": np.round(preds, 4)}
    )
    out.to_csv("predictions.csv", index=False)
    print(f"Wrote {len(out)} predictions to predictions.csv")


if __name__ == "__main__":
    main()