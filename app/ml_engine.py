"""Automated ML: task detection, model selection (sklearn / XGBoost / MLP), evaluation, anomaly detection."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, IsolationForest,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, classification_report, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # optional
    XGBClassifier = XGBRegressor = None


def find_date_col(df: pd.DataFrame):
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
        if df[c].dtype == object and any(k in c.lower() for k in ("date", "time", "day", "month")):
            if pd.to_datetime(df[c], errors="coerce").notna().mean() > 0.9:
                return c
    return None


def detect_task(y: pd.Series) -> str:
    if y.dtype == object or y.dtype == bool or str(y.dtype) == "category" or y.nunique() <= 10:
        return "classification"
    return "regression"


def prepare(df: pd.DataFrame, target: str):
    d = df.dropna(subset=[target]).copy()
    y = d[target]
    X = d.drop(columns=[target])
    dc = find_date_col(X)
    drop = [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c]) or c == dc
            or (X[c].dtype == object and X[c].nunique() > 50)]
    X = pd.get_dummies(X.drop(columns=drop), drop_first=True).astype(float)
    X = X.fillna(X.median(numeric_only=True)).fillna(0)
    return X, y


def _candidates(task: str):
    if task == "classification":
        m = {"LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
             "RandomForest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
             "GradientBoosting": GradientBoostingClassifier(random_state=42),
             "NeuralNet (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32),
                                                                             max_iter=400, random_state=42))}
        if XGBClassifier:
            m["XGBoost"] = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, eval_metric="logloss", verbosity=0)
        return m, "accuracy"
    m = {"Ridge": make_pipeline(StandardScaler(), Ridge()),
         "RandomForest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
         "GradientBoosting": GradientBoostingRegressor(random_state=42),
         "NeuralNet (MLP)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32),
                                                                         max_iter=500, random_state=42))}
    if XGBRegressor:
        m["XGBoost"] = XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.1, verbosity=0)
    return m, "r2"


def quality_report(df: pd.DataFrame) -> dict:
    rows = len(df)
    missing = df.isna().sum()
    details = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(dtype) for dtype in df.dtypes],
        "missing": [int(missing[c]) for c in df.columns],
        "missing_pct": [round(float(missing[c] / max(rows, 1) * 100), 2) for c in df.columns],
        "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    missing_pct = float(df.isna().to_numpy().mean() * 100) if df.size else 0.0
    duplicate_pct = float(df.duplicated().mean() * 100) if rows else 0.0
    return {
        "score": round(max(0.0, 100.0 - missing_pct - duplicate_pct), 1),
        "rows": rows,
        "columns": len(df.columns),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "details": details,
    }


def clean_data(
    df: pd.DataFrame,
    remove_duplicates: bool = False,
    numeric_strategy: str = "none",
    categorical_strategy: str = "none",
    categorical_fill: str = "Unknown",
) -> pd.DataFrame:
    numeric_strategies = {"none", "mean", "median", "zero"}
    categorical_strategies = {"none", "mode", "constant"}
    if numeric_strategy not in numeric_strategies:
        raise ValueError(f"numeric_strategy must be one of {sorted(numeric_strategies)}")
    if categorical_strategy not in categorical_strategies:
        raise ValueError(f"categorical_strategy must be one of {sorted(categorical_strategies)}")
    cleaned = df.copy()
    if remove_duplicates:
        cleaned = cleaned.drop_duplicates()
    numeric = cleaned.select_dtypes(include="number").columns
    if numeric_strategy == "mean":
        cleaned[numeric] = cleaned[numeric].fillna(cleaned[numeric].mean())
    elif numeric_strategy == "median":
        cleaned[numeric] = cleaned[numeric].fillna(cleaned[numeric].median())
    elif numeric_strategy == "zero":
        cleaned[numeric] = cleaned[numeric].fillna(0)
    categorical = cleaned.select_dtypes(exclude="number").columns
    if categorical_strategy == "mode":
        for column in categorical:
            modes = cleaned[column].mode(dropna=True)
            if not modes.empty:
                cleaned[column] = cleaned[column].fillna(modes.iloc[0])
    elif categorical_strategy == "constant":
        cleaned[categorical] = cleaned[categorical].fillna(categorical_fill)
    return cleaned


def train_best(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.25,
    cv_folds: int = 3,
    threshold: float = 0.5,
) -> dict:
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5")
    if not 2 <= cv_folds <= 10:
        raise ValueError("cv_folds must be between 2 and 10")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} was not found")
    X, y = prepare(df, target)
    if X.empty or X.shape[1] == 0:
        raise ValueError("Training requires at least one usable feature column")
    if y.nunique() < 2:
        raise ValueError("Training requires at least two distinct target values")
    task = detect_task(y)
    le = None
    if task == "classification":
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), index=y.index)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42,
                                          stratify=y if task == "classification" and y.value_counts().min() > 1 else None)
    models, scoring = _candidates(task)
    rows, fitted = [], {}
    for name, mdl in models.items():
        try:
            cv = cross_val_score(mdl, Xtr, ytr, cv=cv_folds, scoring=scoring).mean()
            mdl.fit(Xtr, ytr)
            p = mdl.predict(Xte)
            if task == "classification" and len(le.classes_) == 2 and hasattr(mdl, "predict_proba"):
                p = (mdl.predict_proba(Xte)[:, 1] >= threshold).astype(int)
            test = accuracy_score(yte, p) if task == "classification" else r2_score(yte, p)
            rows.append({"model": name, f"cv_{scoring}": round(cv, 4), f"test_{scoring}": round(test, 4)})
            fitted[name] = mdl
        except Exception as e:
            rows.append({"model": name, f"cv_{scoring}": np.nan, f"test_{scoring}": np.nan, "error": str(e)[:60]})
    if not fitted:
        errors = "; ".join(
            f"{row['model']}: {row.get('error', 'Unknown fit error')}"
            for row in rows
            if pd.notna(row.get("error", np.nan))
        )
        raise RuntimeError(f"No model could be trained. {errors}")
    lb = pd.DataFrame(rows).sort_values(f"cv_{scoring}", ascending=False).reset_index(drop=True)
    best = lb.iloc[0]["model"]
    mdl = fitted[best]
    pred = mdl.predict(Xte)
    proba = mdl.predict_proba(Xte) if task == "classification" and hasattr(mdl, "predict_proba") else None
    if task == "classification" and proba is not None and proba.shape[1] == 2:
        pred = (proba[:, 1] >= threshold).astype(int)
    if task == "classification":
        metrics = {"accuracy": accuracy_score(yte, pred), "f1_weighted": f1_score(yte, pred, average="weighted")}
        class_report = classification_report(
            yte,
            pred,
            labels=list(range(len(le.classes_))),
            target_names=le.classes_.tolist(),
            output_dict=True,
            zero_division=0,
        )
    else:
        metrics = {"r2": r2_score(yte, pred), "mae": mean_absolute_error(yte, pred),
                   "rmse": float(np.sqrt(mean_squared_error(yte, pred)))}
        class_report = None
    final = mdl[-1] if hasattr(mdl, "steps") else mdl
    if hasattr(final, "feature_importances_"):
        imp = pd.Series(final.feature_importances_, index=X.columns)
    elif hasattr(final, "coef_"):
        imp = pd.Series(np.abs(np.atleast_2d(final.coef_)).mean(axis=0), index=X.columns)
    else:
        pi = permutation_importance(mdl, Xte, yte, n_repeats=3, random_state=42)
        imp = pd.Series(pi.importances_mean, index=X.columns)
    loss = None
    if "NeuralNet (MLP)" in fitted:
        loss = list(fitted["NeuralNet (MLP)"][-1].loss_curve_)
    return {"task": task, "target": target, "best": best, "leaderboard": lb, "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
            "importances": imp.sort_values(ascending=False), "y_test": yte.values, "y_pred": pred, "proba": proba,
            "classes": list(le.classes_) if le is not None else None, "loss_curve": loss, "model": mdl, "n_features": X.shape[1],
            "feature_columns": list(X.columns), "test_indices": list(yte.index), "cv_folds": cv_folds,
            "test_size": test_size, "threshold": threshold, "class_report": class_report}


def prediction_frame(result: dict) -> pd.DataFrame:
    actual = result["y_test"]
    predicted = result["y_pred"]
    classes = result.get("classes")
    if classes is not None:
        actual = [classes[int(value)] for value in actual]
        predicted = [classes[int(value)] for value in predicted]
    output = pd.DataFrame({
        "row_index": result["test_indices"],
        "actual": actual,
        "predicted": predicted,
    })
    if result.get("proba") is not None:
        for index, label in enumerate(classes or range(result["proba"].shape[1])):
            output[f"probability_{label}"] = result["proba"][:, index]
    return output


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    num = df.select_dtypes("number").dropna(axis=1, how="all")
    out = df.copy()
    if num.shape[1] == 0:
        out["anomaly"] = False
        return out
    Z = num.fillna(num.median())
    iso = IsolationForest(contamination=contamination, random_state=42).fit(Z)
    out["anomaly_score"] = -iso.score_samples(Z)
    out["anomaly"] = iso.predict(Z) == -1
    return out


def profile(df: pd.DataFrame) -> dict:
    return {"rows": len(df), "cols": df.shape[1], "missing_pct": round(float(df.isna().mean().mean() * 100), 2),
            "numeric": df.select_dtypes("number").columns.tolist(),
            "categorical": df.select_dtypes(exclude="number").columns.tolist(),
            "duplicates": int(df.duplicated().sum())}
