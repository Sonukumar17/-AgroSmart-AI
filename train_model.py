"""Train reproducible AgroSmart classification and yield regression models."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
SEED = 42
REC_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
YIELD_FEATURES = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop"]


def validate_recommendation_input(values: dict, ranges: dict) -> dict:
    """Return numeric features after rejecting missing, non-finite or out-of-range values."""
    cleaned = {}
    for feature in REC_FEATURES:
        if feature not in values:
            raise ValueError(f"Missing input: {feature}")
        try:
            value = float(values[feature])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{feature} must be a number") from exc
        if not np.isfinite(value):
            raise ValueError(f"{feature} must be finite")
        lower, upper = ranges[feature]
        if not lower <= value <= upper:
            raise ValueError(f"{feature} must be between {lower:.2f} and {upper:.2f} (training data range)")
        cleaned[feature] = value
    return cleaned


def load_recommendation_data(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA / "Crop_recommendation.csv")
    missing = set(REC_FEATURES + ["label"]) - set(df.columns)
    if missing:
        raise ValueError(f"Crop recommendation CSV is missing columns: {sorted(missing)}")
    df = df[REC_FEATURES + ["label"]].copy()
    for col in REC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["label"] = df["label"].astype("string").str.strip()
    df = df.dropna(subset=["label"])
    df[REC_FEATURES] = df[REC_FEATURES].replace([np.inf, -np.inf], np.nan)
    df = df.drop_duplicates()
    if df.empty:
        raise ValueError("Crop recommendation CSV has no usable observations.")
    return df


def load_yield_data(path: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA / "Crop_yield.csv")
    aliases = {c.lower().strip(): c for c in df.columns}
    expected = ["state_name", "district_name", "crop_year", "season", "crop", "area", "production"]
    if any(c not in aliases for c in expected):
        raise ValueError(f"Crop_yield.csv must contain: {', '.join(expected)}. Found: {list(df.columns)}")
    df = df.rename(columns={aliases[c]: c for c in expected})
    df = df.rename(columns={"state_name":"State_Name", "district_name":"District_Name",
                           "crop_year":"Crop_Year", "season":"Season", "crop":"Crop",
                           "area":"Area", "production":"Production"})
    for c in ["State_Name", "District_Name", "Season", "Crop"]:
        df[c] = df[c].astype("string").str.strip()
    for c in ["Crop_Year", "Area", "Production"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=YIELD_FEATURES + ["Area", "Production"])
    df = df[(df.Area > 0) & (df.Production > 0)]
    # Yield and production share the source's recorded crop-specific unit.
    df["Yield_per_ha"] = df["Production"] / df["Area"]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Yield_per_ha"])
    # Remove impossible numerical artifacts while retaining the observed source data.
    df = df[df["Yield_per_ha"] > 0].drop_duplicates()
    if len(df) < 100:
        raise ValueError("Crop-yield data has fewer than 100 valid observations after cleaning.")
    return df


def numeric_pipeline(model):
    prep = ColumnTransformer([("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), REC_FEATURES)], remainder="drop")
    return Pipeline([("preprocess", prep), ("model", model)])


def yield_pipeline(model):
    numeric = ["Crop_Year"]
    categorical = ["State_Name", "District_Name", "Season", "Crop"]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("preprocess", prep), ("model", model)])


def train_all() -> dict:
    MODELS.mkdir(exist_ok=True)
    rec = load_recommendation_data()
    X, y = rec[REC_FEATURES], rec["label"].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.20, random_state=SEED, stratify=y)
    clf = numeric_pipeline(RandomForestClassifier(n_estimators=350, min_samples_leaf=1,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=-1))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    rec_metrics = {"accuracy": float(accuracy_score(yte, pred)),
                   "precision_weighted": float(__import__("sklearn.metrics", fromlist=["precision_score"]).precision_score(yte, pred, average="weighted", zero_division=0)),
                   "recall_weighted": float(__import__("sklearn.metrics", fromlist=["recall_score"]).recall_score(yte, pred, average="weighted", zero_division=0)),
                   "f1_weighted": float(f1_score(yte, pred, average="weighted")),
                   "labels": sorted(y.unique().tolist()),
                   "confusion_matrix": confusion_matrix(yte, pred, labels=sorted(y.unique())).tolist(),
                   "classification_report": classification_report(yte, pred, output_dict=True, zero_division=0),
                   "test_rows": int(len(yte)), "train_rows": int(len(ytr))}
    rec_model = numeric_pipeline(RandomForestClassifier(n_estimators=350, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1)).fit(X, y)
    rec_artifact = {"model": rec_model, "features": REC_FEATURES,
                    "ranges": {c: [float(rec[c].min()), float(rec[c].max())] for c in REC_FEATURES},
                    "metrics": rec_metrics}
    joblib.dump(rec_artifact, MODELS / "crop_recommender.joblib")

    yd = load_yield_data()
    # Keep each state/district/crop/season series together across the split.
    groups = yd["State_Name"].astype(str) + "|" + yd["District_Name"].astype(str) + "|" + yd["Crop"].astype(str) + "|" + yd["Season"].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=SEED)
    train_idx, test_idx = next(splitter.split(yd[YIELD_FEATURES], yd.Yield_per_ha, groups))
    # The source has nearly a quarter million rows. A deterministic, adequately
    # sized sample keeps the beginner setup responsive while evaluation retains
    # every held-out group. The sample comes only from the real observed rows.
    fit_idx = yd.iloc[train_idx].sample(n=min(60_000, len(train_idx)), random_state=SEED).index
    reg = yield_pipeline(RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
        max_leaf_nodes=256, max_features=0.9, max_samples=0.8, random_state=SEED, n_jobs=-1))
    reg.fit(yd.loc[fit_idx, YIELD_FEATURES], yd.loc[fit_idx, "Yield_per_ha"])
    yp = np.maximum(0, reg.predict(yd.iloc[test_idx][YIELD_FEATURES]))
    yt = yd.iloc[test_idx].Yield_per_ha.to_numpy()
    yield_metrics = {"mae": float(mean_absolute_error(yt, yp)),
                     "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
                     "r2": float(r2_score(yt, yp)),
                     "test_rows": int(len(test_idx)), "train_rows": int(len(train_idx)),
                     "split": "GroupShuffleSplit by State/District/Crop/Season; seed=42"}
    final_idx = yd.sample(n=min(80_000, len(yd)), random_state=SEED).index
    reg_model = yield_pipeline(RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
        max_leaf_nodes=256, max_features=0.9, max_samples=0.8, random_state=SEED, n_jobs=-1)).fit(yd.loc[final_idx, YIELD_FEATURES], yd.loc[final_idx, "Yield_per_ha"])
    yield_artifact = {"model": reg_model, "features": YIELD_FEATURES,
        "options": {c: sorted(yd[c].astype(str).unique().tolist()) for c in ["State_Name", "District_Name", "Season", "Crop"]},
        "year_range": [int(yd.Crop_Year.min()), int(yd.Crop_Year.max())],
        "training_rows": int(len(final_idx)), "source_rows_after_cleaning": int(len(yd)), "unit": "source production units per hectare",
        "metrics": yield_metrics}
    joblib.dump(yield_artifact, MODELS / "yield_predictor.joblib")
    # Feature importances are extracted from the fitted full-data pipelines.
    rec_importance = dict(zip(REC_FEATURES, rec_model.named_steps["model"].feature_importances_.tolist()))
    names = reg_model.named_steps["preprocess"].get_feature_names_out().tolist()
    yield_importance = dict(zip(names, reg_model.named_steps["model"].feature_importances_.tolist()))
    results = {"recommendation": rec_metrics, "yield": yield_metrics,
        "data": {"recommendation_rows": int(len(rec)), "recommendation_crops": int(y.nunique()),
                 "yield_rows": int(len(yd)), "yield_crops": int(yd.Crop.nunique()),
                 "yield_regions": int(yd.State_Name.nunique()),
                 "yield_year_range": yield_artifact["year_range"]},
        "feature_importance": {"recommendation": rec_importance, "yield": yield_importance}}
    (MODELS / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(train_all(), indent=2))
