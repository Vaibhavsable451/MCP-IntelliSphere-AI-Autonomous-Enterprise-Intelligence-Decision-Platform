import pandas as pd
from app import analytics, ml_engine

df = pd.read_csv("sample_data/enterprise_churn.csv")


def test_classification_pipeline():
    r = ml_engine.train_best(df, "churned")
    assert r["task"] == "classification" and r["metrics"]["accuracy"] > 0.6
    assert analytics.confusion_fig(r) and analytics.importance_fig(r) and analytics.roc_fig(r) and analytics.loss_fig(r)
    assert analytics.leaderboard_fig(r)
    assert len(ml_engine.prediction_frame(r)) == len(r["y_test"])
    assert r["class_report"] and r["threshold"] == 0.5


def test_regression_and_anomaly():
    r = ml_engine.train_best(df, "revenue")
    assert r["task"] == "regression" and r["metrics"]["r2"] > 0.5
    assert analytics.actual_vs_pred_fig(r)
    anomalies = ml_engine.detect_anomalies(df)
    assert anomalies["anomaly"].sum() > 0
    assert analytics.anomaly_fig(anomalies, "tenure_months", "monthly_spend")
    assert analytics.anomaly_score_fig(anomalies)


def test_quality_report_and_cleaning():
    sample = df.iloc[:3].copy().reset_index(drop=True)
    sample.loc[0, "monthly_spend"] = None
    sample = pd.concat([sample, sample.iloc[[0]]], ignore_index=True)
    report = ml_engine.quality_report(sample)
    cleaned = ml_engine.clean_data(
        sample,
        remove_duplicates=True,
        numeric_strategy="median",
        categorical_strategy="constant",
        categorical_fill="Unknown",
    )
    assert report["score"] < 100
    assert report["duplicates"] == 1
    assert len(cleaned) == 3
    assert cleaned["monthly_spend"].isna().sum() == 0
    assert analytics.missingness_fig(sample)


def test_dynamic_chart_without_llm():
    fig, spec = analytics.chart_from_question(df, "show correlation heatmap")
    assert spec["chart"] == "heatmap" and fig is not None
    story = analytics.auto_insights(df)
    assert len(story) >= 3
    assert all(item["title"] and item["figure"] is not None for item in story)
