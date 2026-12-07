"""Dynamic graph engine (Plotly, dark theme) + question-driven chart generation + Matplotlib export."""
from __future__ import annotations
import io, json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from .ml_engine import find_date_col

T = "plotly_dark"


def _fin(fig, title):
    fig.update_layout(template=T, title=title, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=20, r=20, t=50, b=20))
    return fig


def correlation_heatmap(df):
    c = df.select_dtypes("number").corr()
    if c.empty:
        fig = go.Figure()
        fig.add_annotation(text="Add at least one numeric column to calculate correlations",
                           x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        return _fin(fig, "Correlation heatmap")
    return _fin(px.imshow(c, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1), "Correlation heatmap")


def missingness_fig(df):
    missing = df.isna().sum().rename("missing").reset_index()
    missing.columns = ["column", "missing"]
    missing = missing[missing["missing"] > 0].sort_values("missing")
    if missing.empty:
        fig = go.Figure()
        fig.add_annotation(text="No missing values detected", x=0.5, y=0.5, xref="paper", yref="paper",
                           showarrow=False)
        return _fin(fig, "Missing values by column")
    return _fin(px.bar(missing, x="missing", y="column", orientation="h",
                       color="missing", color_continuous_scale=["#38bdf8", "#fb5075"],
                       labels={"missing": "Missing rows", "column": ""}), "Missing values by column")


def confusion_fig(res):
    cm = confusion_matrix(res["y_test"], res["y_pred"])
    lab = res["classes"] or list(range(len(cm)))
    return _fin(px.imshow(cm, x=lab, y=lab, text_auto=True, color_continuous_scale="Blues",
                          labels=dict(x="Predicted", y="Actual")), "Confusion matrix")


def roc_fig(res):
    if res["proba"] is None:
        return None
    y, p = res["y_test"], res["proba"]
    fig = go.Figure()
    if p.shape[1] == 2:
        f, t, _ = roc_curve(y, p[:, 1])
        fig.add_scatter(x=f, y=t, name=f"AUC={auc(f, t):.3f}")
    else:
        Y = label_binarize(y, classes=list(range(p.shape[1])))
        for i in range(p.shape[1]):
            f, t, _ = roc_curve(Y[:, i], p[:, i])
            fig.add_scatter(x=f, y=t, name=f"{(res['classes'] or list(range(p.shape[1])))[i]} AUC={auc(f, t):.2f}")
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="chance")
    fig.update_xaxes(title="False positive rate")
    fig.update_yaxes(title="True positive rate")
    return _fin(fig, "ROC / AUC")


def importance_fig(res, top=15):
    s = res["importances"].head(top)[::-1]
    return _fin(px.bar(x=s.values, y=s.index, orientation="h", labels=dict(x="importance", y="")), "Feature importance")


def actual_vs_pred_fig(res):
    fig = go.Figure()
    fig.add_scatter(y=res["y_test"], name="Actual", mode="lines")
    fig.add_scatter(y=res["y_pred"], name="Predicted", mode="lines")
    return _fin(fig, "Actual vs predicted")


def residual_fig(res):
    residuals = res["y_test"] - res["y_pred"]
    fig = go.Figure()
    fig.add_scatter(x=res["y_pred"], y=residuals, mode="markers", name="Residual")
    fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
    fig.update_xaxes(title="Predicted")
    fig.update_yaxes(title="Residual")
    return _fin(fig, "Residual analysis")


def residual_distribution_fig(res):
    residuals = res["y_test"] - res["y_pred"]
    return _fin(px.histogram(residuals, nbins=30, labels={"value": "Residual"}, title="Residual distribution"),
                "Residual distribution")


def actual_distribution_fig(res):
    return _fin(px.histogram(res["y_test"], nbins=30, labels={"value": "Actual"}), "Actual value distribution")


def predicted_distribution_fig(res):
    return _fin(px.histogram(res["y_pred"], nbins=30, labels={"value": "Predicted"}), "Predicted value distribution")


def scatter_matrix_fig(df, columns=None):
    columns = (columns or df.select_dtypes("number").columns[:5].tolist())
    if len(columns) < 2:
        return None
    return _fin(px.scatter_matrix(df[columns]), "Numerical scatter matrix")


def pie_chart_fig(df, column):
    counts = df[column].fillna("Missing").value_counts().reset_index()
    counts.columns = [column, "count"]
    return _fin(px.pie(counts, names=column, values="count", title=f"{column} distribution"),
                f"{column} distribution")


def leaderboard_fig(res):
    board = res["leaderboard"]
    score_columns = [c for c in board.columns if c.startswith(("cv_", "test_"))]
    if not score_columns:
        return _fin(go.Figure(), "Model comparison")
    chart = board.melt(id_vars="model", value_vars=score_columns, var_name="score", value_name="value")
    return _fin(px.bar(chart, x="model", y="value", color="score", barmode="group",
                       labels={"model": "Model", "value": "Score", "score": "Evaluation"}),
                "Cross-validation vs holdout model scores")


def loss_fig(res):
    if not res.get("loss_curve"):
        return None
    return _fin(px.line(y=res["loss_curve"], labels=dict(y="loss", index="epoch")), "Neural network training loss")


def anomaly_fig(adf, x=None, y=None):
    num = adf.select_dtypes("number").drop(columns=["anomaly_score"], errors="ignore").columns.tolist()
    if not num:
        fig = go.Figure()
        fig.add_annotation(text="No numeric features available for anomaly visualization",
                           x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        return _fin(fig, "Anomaly detection")
    x = x or num[0]
    y = y or (num[1] if len(num) > 1 else num[0])
    plot_df = adf.copy()
    plot_df["anomaly_status"] = plot_df["anomaly"].map({False: "Typical", True: "Anomaly"})
    hover = [c for c in adf.columns if c not in (x, y, "anomaly")][:5]
    fig = px.scatter(
        plot_df,
        x=x,
        y=y,
        color="anomaly_status",
        symbol="anomaly_status",
        size="anomaly_score" if "anomaly_score" in plot_df else None,
        size_max=17,
        marginal_x="histogram",
        marginal_y="histogram",
        hover_data=hover,
        color_discrete_map={"Typical": "#38bdf8", "Anomaly": "#fb5075"},
        category_orders={"anomaly_status": ["Typical", "Anomaly"]},
        labels={"anomaly_status": "Record", "anomaly_score": "Risk score"},
    )
    fig.update_traces(marker=dict(opacity=0.82, line=dict(width=0.7, color="#07111f")))
    fig.update_xaxes(title=x, showgrid=True, gridcolor="rgba(148,163,184,.14)")
    fig.update_yaxes(title=y, showgrid=True, gridcolor="rgba(148,163,184,.14)")
    return _fin(fig, f"Anomaly map · {x} vs {y}")


def anomaly_score_fig(adf):
    if "anomaly_score" not in adf or "anomaly" not in adf:
        return _fin(go.Figure(), "Anomaly risk score")
    plot_df = adf.assign(
        anomaly_status=adf["anomaly"].map({False: "Typical", True: "Anomaly"})
    )
    fig = px.histogram(
        plot_df,
        x="anomaly_score",
        color="anomaly_status",
        nbins=32,
        barmode="overlay",
        opacity=0.78,
        color_discrete_map={"Typical": "#38bdf8", "Anomaly": "#fb5075"},
        category_orders={"anomaly_status": ["Typical", "Anomaly"]},
        labels={"anomaly_score": "Isolation Forest risk score", "anomaly_status": "Record"},
    )
    anomaly_scores = plot_df.loc[plot_df["anomaly"], "anomaly_score"]
    if not anomaly_scores.empty:
        fig.add_vline(x=float(anomaly_scores.min()), line_dash="dash", line_color="#fb5075",
                      annotation_text="Anomaly boundary", annotation_position="top right")
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,.14)")
    fig.update_yaxes(title="Records", showgrid=True, gridcolor="rgba(148,163,184,.14)")
    return _fin(fig, "Anomaly risk score distribution")


def trend_fig(df, y):
    d = find_date_col(df)
    if not d:
        return None
    t = df.assign(**{d: pd.to_datetime(df[d], errors="coerce")}).sort_values(d)
    t["rolling_mean"] = t[y].rolling(7, min_periods=1).mean()
    return _fin(px.line(t, x=d, y=[y, "rolling_mean"]), f"Time-series trend: {y}")


def chart_from_spec(df, s: dict):
    kind, x, y = s.get("chart", "bar"), s.get("x"), s.get("y")
    x = x if x in df.columns else None
    y = y if y in df.columns else None
    num = df.select_dtypes("number").columns.tolist()
    cat = [c for c in df.columns if c not in num]
    title = s.get("title", "AI-generated chart")
    if kind == "heatmap":
        return correlation_heatmap(df)
    if kind == "hist":
        return _fin(px.histogram(df, x=x or num[0]), title)
    if kind == "box":
        return _fin(px.box(df, x=x if x in cat else None, y=y or num[0]), title)
    if kind == "scatter":
        return _fin(px.scatter(df, x=x or num[0], y=y or num[min(1, len(num) - 1)]), title)
    if kind == "line":
        return _fin(px.line(df.sort_values(x) if x else df, x=x, y=y or num[0]), title)
    x = x or (cat[0] if cat else num[0])
    if y and y != x:
        g = df.groupby(x)[y].agg(s.get("agg", "mean")).reset_index()
    else:
        g = df[x].value_counts().reset_index()
    return _fin(px.bar(g, x=g.columns[0], y=g.columns[1]), title)


def chart_from_question(df, question: str, llm=None):
    """LLM picks a chart spec from the question + schema; heuristic fallback when no LLM."""
    schema = {c: str(t) for c, t in df.dtypes.items()}
    spec = None
    if llm is not None and llm.available:
        try:
            p = ('Return ONLY JSON {"chart":"line|bar|scatter|hist|box|heatmap","x":col,"y":col,"agg":"mean|sum|count","title":str} '
                 f"best answering the question.\nColumns: {schema}\nQuestion: {question}")
            spec = json.loads(llm.chat(p, json_mode=True, temperature=0))
        except Exception:
            spec = None
    if spec is None:
        q = question.lower()
        num = df.select_dtypes("number").columns.tolist()
        spec = {"chart": "heatmap" if "correl" in q else "line" if "trend" in q else "hist" if "distrib" in q else "bar",
                "x": find_date_col(df) if "trend" in q else None, "y": num[0] if num else None}
    return chart_from_spec(df, spec), spec


def auto_insights(df):
    """Build a small, deterministic set of useful charts without sending data to an LLM."""
    insights = []
    numeric = df.select_dtypes("number").columns.tolist()
    categorical = [
        column for column in df.select_dtypes(exclude="number").columns
        if column != find_date_col(df) and 1 < df[column].nunique(dropna=True) <= 12
    ]

    if len(numeric) > 1:
        correlation = df[numeric].corr().abs()
        upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
        pairs = upper.stack().sort_values(ascending=False)
        if not pairs.empty:
            left, right = pairs.index[0]
            value = float(df[left].corr(df[right]))
            fig = px.scatter(df, x=left, y=right, opacity=0.72,
                             color_discrete_sequence=["#38bdf8"])
            fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,.14)")
            fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,.14)")
            insights.append({
                "title": "Strongest numeric relationship",
                "detail": f"{left} and {right} have a correlation of {value:.2f}. Correlation is a relationship, not proof of cause.",
                "figure": _fin(fig, f"{left} vs {right} · r={value:.2f}"),
            })

    date_column = find_date_col(df)
    if date_column and numeric:
        fig = trend_fig(df, numeric[0])
        if fig is not None:
            insights.append({
                "title": "Time-based movement",
                "detail": f"Trend and rolling average for {numeric[0]} across {date_column}.",
                "figure": fig,
            })

    if numeric:
        skew = df[numeric].skew().abs().dropna()
        column = skew.idxmax() if not skew.empty else numeric[0]
        fig = px.histogram(df, x=column, nbins=30, color_discrete_sequence=["#818cf8"])
        insights.append({
            "title": "Value distribution",
            "detail": f"Inspect the shape and spread of {column}; long tails can indicate unusual segments or outliers.",
            "figure": _fin(fig, f"Distribution of {column}"),
        })

    if categorical:
        column = max(categorical, key=lambda name: df[name].nunique(dropna=True))
        insights.append({
            "title": "Category composition",
            "detail": f"Breakdown of {column} categories; use it to spot dominant or underrepresented groups.",
            "figure": pie_chart_fig(df, column),
        })

    if df.isna().any().any():
        insights.append({
            "title": "Data completeness",
            "detail": f"{int(df.isna().sum().sum()):,} missing cells were found. Review before relying on model or chart results.",
            "figure": missingness_fig(df),
        })

    return insights[:4]


def matplotlib_importance(res) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = res["importances"].head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(s.index, s.values, color="#38bdf8")
    ax.set_title("Feature importance")
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return b.getvalue()
