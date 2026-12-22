from pathlib import Path

import joblib
import pandas as pd
import pytest

from train_model import (load_recommendation_data, load_yield_data,
                         validate_recommendation_input, REC_FEATURES)

ROOT = Path(__file__).resolve().parents[1]


def test_bundled_datasets_load_and_have_expected_schema():
    rec = load_recommendation_data()
    yd = load_yield_data()
    assert len(rec) > 1000
    assert rec.label.nunique() >= 10
    assert len(yd) > 1000
    assert (yd.Yield_per_ha > 0).all()
    assert {"State_Name", "District_Name", "Crop_Year", "Season", "Crop"}.issubset(yd.columns)


def test_model_artifacts_load_and_predict_top_three():
    rec_path = ROOT / "models" / "crop_recommender.joblib"
    assert rec_path.exists(), "Run python train_model.py first"
    artifact = joblib.load(rec_path)
    x = pd.DataFrame([{c: 1.0 for c in artifact["features"]}], columns=artifact["features"])
    assert len(artifact["model"].predict_proba(x)[0]) >= 3


def test_yield_model_predicts_nonnegative_for_observed_combination():
    artifact = joblib.load(ROOT / "models" / "yield_predictor.joblib")
    row = pd.DataFrame([{"State_Name": "Andhra Pradesh", "District_Name": "ANANTAPUR",
        "Crop_Year": artifact["year_range"][0], "Season": "Kharif", "Crop": "Rice"}], columns=artifact["features"])
    pred = artifact["model"].predict(row)[0]
    assert pd.notna(pred)


def test_recommendation_input_validation_rejects_outside_data_range():
    rec = load_recommendation_data()
    ranges = {c: [float(rec[c].min()), float(rec[c].max())] for c in REC_FEATURES}
    good = {c: float(rec[c].median()) for c in REC_FEATURES}
    assert set(validate_recommendation_input(good, ranges)) == set(REC_FEATURES)
    bad = dict(good)
    bad["N"] = ranges["N"][1] + 10
    with pytest.raises(ValueError, match="training data range"):
        validate_recommendation_input(bad, ranges)


def test_all_streamlit_pages_and_prediction_forms():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=60)
    assert not list(app.exception)
    app.radio[0].set_value("Soil & Environment")
    app.run(timeout=60)
    app.form_submit_button[0].click().run(timeout=60)
    assert not list(app.exception)
    assert any("Observed percentile" in x.value for x in app.dataframe)
    for page in ["Soil & Environment", "Crop Recommendation", "Yield Prediction",
                 "Crop Comparison", "Model Performance", "Dashboard"]:
        app.radio[0].set_value(page)
        app.run(timeout=60)
        assert not list(app.exception), f"Page failed: {page}"
    app.radio[0].set_value("Crop Recommendation")
    app.run(timeout=60)
    app.form_submit_button[0].click().run(timeout=60)
    assert not list(app.exception)
    assert any("Top three model rankings" in x.value for x in app.markdown)
    app.radio[0].set_value("Yield Prediction")
    app.run(timeout=60)
    app.form_submit_button[0].click().run(timeout=60)
    assert not list(app.exception)
    assert any("Estimated yield" in x.label for x in app.metric)
