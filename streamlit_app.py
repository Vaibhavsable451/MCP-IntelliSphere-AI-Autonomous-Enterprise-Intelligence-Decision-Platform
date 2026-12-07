"""IntelliSphere AI - Streamlit UI.  Run: streamlit run streamlit_app.py"""
import json
import pickle
import pandas as pd
import streamlit as st

from app import analytics, ml_engine
from app.agents import build_graph, revise_report
from app.llm import LLM, LLMUnavailable
from app.rag import KnowledgeBase, read_file

st.set_page_config(page_title="IntelliSphere AI", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.stApp{background:radial-gradient(1200px 600px at 10% -10%,#0b2a55 0%,#050b18 55%)}
.hero{padding:28px 32px;border-radius:20px;border:1px solid #1e3a66;
  background:linear-gradient(135deg,rgba(56,189,248,.14),rgba(99,102,241,.14));margin-bottom:18px}
.hero h1{margin:0;font-size:2.1rem;background:linear-gradient(90deg,#38bdf8,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero p{margin:6px 0 0;color:#9bb4d6}
.pill{display:inline-block;padding:3px 10px;border-radius:999px;border:1px solid #1e3a66;background:#0b1a33;color:#7dd3fc;font-size:.75rem;margin-right:6px}
div[data-testid="stMetric"]{background:rgba(11,26,51,.8);border:1px solid #1e3a66;border-radius:14px;padding:12px 16px}
.stTabs [data-baseweb="tab"]{border-radius:10px 10px 0 0;padding:10px 16px}
</style>
<div class="hero"><h1>🧠 IntelliSphere AI</h1>
<p>Autonomous Enterprise Intelligence &amp; Decision Platform</p>
<span class="pill">LangGraph</span><span class="pill">Groq · gpt-oss-120b</span><span class="pill">Gemini</span>
<span class="pill">Pinecone</span><span class="pill">Agentic RAG</span><span class="pill">AutoML</span></div>
""", unsafe_allow_html=True)


@st.cache_resource
def services():
    return LLM(), KnowledgeBase()


llm, kb = services()
ss = st.session_state
for k in ("df", "raw_df", "ml", "run"):
    ss.setdefault(k, None)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ Control Center")
    st.caption("LLM providers (priority order)")
    st.write(" → ".join(f"`{p}`" for p in llm.providers) if llm.available else "⚠️ No API key found - add one to `.env`")
    st.caption(f"Vector store: `{kb.backend}` · chunks: {kb.count()}")
    up = st.file_uploader("Upload dataset (CSV)", type="csv")
    if st.button("Load sample dataset", width="stretch"):
        ss.raw_df = pd.read_csv("sample_data/enterprise_churn.csv")
        ss.df = ss.raw_df.copy()
        ss.ml = None
        ss.run = None
    if up is not None and (ss.get("fname") != up.name):
        ss.raw_df = pd.read_csv(up)
        ss.df, ss.fname, ss.ml, ss.run = ss.raw_df.copy(), up.name, None, None

df = ss.df
tabs = st.tabs(["📊 Data", "💬 Ask & Visualize", "🤖 ML Lab", "📚 Knowledge (RAG)", "🧭 Agent Workflow"])

# ---------------- Data ----------------
with tabs[0]:
    if df is None:
        st.info("Upload a CSV or load the sample dataset from the sidebar.")
    else:
        p = ml_engine.profile(df)
        quality = ml_engine.quality_report(df)
        c = st.columns(5)
        c[0].metric("Rows", f"{p['rows']:,}")
        c[1].metric("Columns", p["cols"])
        c[2].metric("Missing %", p["missing_pct"])
        c[3].metric("Duplicates", p["duplicates"])
        c[4].metric("Quality score", f"{quality['score']:.1f}/100")
        st.caption("Quality score reflects missing cells and duplicate rows; it is a quick data-health indicator, not a validation guarantee.")
        qleft, qright = st.columns([1.2, 1])
        qleft.dataframe(quality["details"], hide_index=True, width="stretch")
        qright.plotly_chart(analytics.missingness_fig(df), width="stretch", key="data-missingness")
        st.download_button(
            "Download data quality report (CSV)",
            quality["details"].to_csv(index=False),
            "data_quality_report.csv",
            "text/csv",
            key="download-quality-report",
        )

        with st.expander("🧹 Clean the dataset"):
            with st.form("clean-data-form"):
                remove_duplicates = st.checkbox("Remove duplicate rows", value=True)
                numeric_strategy = st.selectbox(
                    "Fill missing numeric values",
                    ["none", "median", "mean", "zero"],
                    format_func=lambda value: {"none": "Leave unchanged", "median": "Median", "mean": "Mean", "zero": "Zero"}[value],
                )
                categorical_strategy = st.selectbox(
                    "Fill missing text/category values",
                    ["none", "mode", "constant"],
                    format_func=lambda value: {"none": "Leave unchanged", "mode": "Most common value", "constant": "Custom value"}[value],
                )
                categorical_fill = st.text_input("Custom category fill value", "Unknown")
                apply_cleaning = st.form_submit_button("Apply cleaning to active dataset")
            if apply_cleaning:
                try:
                    ss.df = ml_engine.clean_data(
                        df,
                        remove_duplicates=remove_duplicates,
                        numeric_strategy=numeric_strategy,
                        categorical_strategy=categorical_strategy,
                        categorical_fill=categorical_fill,
                    )
                    ss.ml = None
                    ss.run = None
                    st.rerun()
                except (TypeError, ValueError) as e:
                    st.error(f"Could not clean the dataset: {e}")
            if ss.raw_df is not None and st.button("Restore original dataset", key="restore-original-data"):
                ss.df = ss.raw_df.copy()
                ss.ml = None
                ss.run = None
                st.rerun()

        st.subheader("Explore and export rows")
        filter_options = ["No filter"] + p["categorical"] + p["numeric"]
        filter_col = st.selectbox("Filter by column", filter_options, key="data-filter-column")
        filtered_df = df
        if filter_col in p["categorical"]:
            options = sorted(df[filter_col].dropna().unique().tolist(), key=str)
            selected = st.multiselect("Keep values", options, default=options, key="data-filter-category")
            include_missing = st.checkbox("Include missing values", value=True, key="data-filter-missing")
            mask = df[filter_col].isin(selected)
            if include_missing:
                mask |= df[filter_col].isna()
            filtered_df = df.loc[mask]
        elif filter_col in p["numeric"]:
            values = df[filter_col].dropna()
            if not values.empty:
                lower, upper = float(values.min()), float(values.max())
                if lower < upper:
                    low, high = st.slider(
                        f"Range for {filter_col}",
                        min_value=lower,
                        max_value=upper,
                        value=(lower, upper),
                        key="data-filter-numeric",
                    )
                    filtered_df = df[df[filter_col].between(low, high) | df[filter_col].isna()]
                else:
                    st.caption(f"All non-missing values in {filter_col} are {lower:g}.")
        row_limit = st.slider("Preview rows", 1, max(len(filtered_df), 1), min(200, max(len(filtered_df), 1)), key="data-preview-limit")
        st.caption(f"Showing {min(row_limit, len(filtered_df)):,} of {len(filtered_df):,} filtered rows.")
        st.dataframe(filtered_df.head(row_limit), width="stretch")
        st.download_button(
            "Download filtered data (CSV)",
            filtered_df.to_csv(index=False),
            "filtered_data.csv",
            "text/csv",
            key="download-filtered-data",
        )
        if len(p["numeric"]) > 1:
            st.plotly_chart(analytics.correlation_heatmap(df), width="stretch", key="data-correlation")

# ---------------- Ask & Visualize ----------------
with tabs[1]:
    if df is None:
        st.info("Load data first.")
    else:
        q = st.text_input("Ask anything about your data", placeholder="e.g. Show average revenue by plan  /  trend of monthly spend")
        if q:
            fig, spec = analytics.chart_from_question(df, q, llm)
            st.plotly_chart(fig, width="stretch", key="question-chart")
            with st.expander("Chart spec chosen by the AI"):
                st.json(spec)
        with st.expander("✨ Auto Insight Studio", expanded=True):
            st.caption("Discover data patterns and build charts locally. Dataset rows are not sent to an AI provider.")
            if st.button("Generate data story", type="primary", key="generate-data-story"):
                ss.show_data_story = True
            if ss.get("show_data_story"):
                story = analytics.auto_insights(df)
                if not story:
                    st.info("Add numeric or low-cardinality category columns to generate useful insights.")
                for start in range(0, len(story), 2):
                    story_columns = st.columns(2)
                    for column, insight in zip(story_columns, story[start:start + 2]):
                        column.markdown(f"**{insight['title']}**")
                        column.caption(insight["detail"])
                        column.plotly_chart(
                            insight["figure"],
                            width="stretch",
                            key=f"auto-insight-{start}-{insight['title']}",
                        )
        st.subheader("Anomaly detection")
        cont = st.slider("Expected anomaly rate", 0.01, 0.2, 0.05)
        adf = ml_engine.detect_anomalies(df, cont)
        anomaly_count = int(adf["anomaly"].sum())
        total_rows = len(adf)
        anomaly_rate = anomaly_count / total_rows * 100 if total_rows else 0
        typical_score = adf.loc[~adf["anomaly"], "anomaly_score"].mean() if "anomaly_score" in adf else None
        highest_score = adf["anomaly_score"].max() if "anomaly_score" in adf else None
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Records scanned", f"{total_rows:,}")
        k2.metric("Anomalies found", f"{anomaly_count:,}")
        k3.metric("Anomaly rate", f"{anomaly_rate:.1f}%")
        k4.metric("Highest risk score", f"{highest_score:.3f}" if pd.notna(highest_score) else "N/A")
        numeric_features = adf.select_dtypes("number").drop(columns=["anomaly_score"], errors="ignore").columns.tolist()
        if numeric_features:
            x_default = numeric_features.index("tenure_months") if "tenure_months" in numeric_features else 0
            y_default = numeric_features.index("monthly_spend") if "monthly_spend" in numeric_features else min(1, len(numeric_features) - 1)
            fx, fy = st.columns(2)
            x_feature = fx.selectbox("Horizontal feature", numeric_features, index=x_default, key="anomaly-x-feature")
            y_feature = fy.selectbox("Vertical feature", numeric_features, index=y_default, key="anomaly-y-feature")
            c1, c2 = st.columns([1.6, 1])
            c1.plotly_chart(analytics.anomaly_fig(adf, x_feature, y_feature), width="stretch", key="anomaly-chart")
            c2.plotly_chart(analytics.anomaly_score_fig(adf), width="stretch", key="anomaly-score-chart")
            outliers = adf.loc[adf["anomaly"]].sort_values("anomaly_score", ascending=False)
            with st.expander(f"Review flagged records ({len(outliers)})"):
                st.dataframe(outliers.head(100), width="stretch")
                st.download_button(
                    "Download anomaly records (CSV)",
                    outliers.to_csv(index=False),
                    "anomaly_records.csv",
                    "text/csv",
                    key="download-anomaly-records",
                )
            if pd.notna(typical_score):
                st.caption(f"Typical-record average risk score: {typical_score:.3f}. Hover points to inspect record details.")
        else:
            st.info("Anomaly detection needs at least one numeric column in this dataset.")

# ---------------- ML Lab ----------------
with tabs[2]:
    if df is None:
        st.info("Load data first.")
    else:
        target = st.selectbox("Target column", df.columns, index=list(df.columns).index("churned") if "churned" in df.columns else len(df.columns) - 1)
        settings_cols = st.columns(3)
        test_size = settings_cols[0].slider("Holdout test split", 0.1, 0.5, 0.25, 0.05, key="ml-test-size")
        cv_folds = settings_cols[1].slider("Cross-validation folds", 2, 5, 3, key="ml-cv-folds")
        target_is_binary = df[target].dropna().nunique() == 2
        threshold = settings_cols[2].slider(
            "Positive-class threshold",
            0.1,
            0.9,
            0.5,
            0.05,
            disabled=not target_is_binary,
            key="ml-class-threshold",
        )
        if st.button("🚀 Train & compare models", type="primary"):
            with st.spinner("Cross-validating candidate models..."):
                try:
                    ss.ml = ml_engine.train_best(
                        df,
                        target,
                        test_size=test_size,
                        cv_folds=cv_folds,
                        threshold=threshold,
                    )
                except Exception as e:
                    ss.ml = None
                    st.error(f"Model training failed: {e}")
        r = ss.ml
        if r:
            st.success(f"Best model: **{r['best']}** · task: {r['task']}")
            cols = st.columns(len(r["metrics"]))
            for col, (k, v) in zip(cols, r["metrics"].items()):
                col.metric(k.upper(), v)
            st.dataframe(r["leaderboard"], width="stretch")
            st.plotly_chart(analytics.leaderboard_fig(r), width="stretch", key="ml-leaderboard")
            predictions = ml_engine.prediction_frame(r)
            artifact = pickle.dumps({
                "model": r["model"],
                "feature_columns": r["feature_columns"],
                "target": r["target"],
                "task": r["task"],
                "classes": r["classes"],
                "threshold": r["threshold"],
            })
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download holdout predictions (CSV)",
                predictions.to_csv(index=False),
                "holdout_predictions.csv",
                "text/csv",
                key="download-holdout-predictions",
            )
            dl2.download_button(
                "Download trained model bundle",
                artifact,
                "intellisphere_model.pkl",
                "application/octet-stream",
                key="download-trained-model",
                help="Includes the fitted estimator and its encoded feature-column schema.",
            )
            if r["class_report"]:
                st.subheader("Per-class performance")
                st.dataframe(pd.DataFrame(r["class_report"]).transpose(), width="stretch")
            a, b = st.columns(2)
            a.plotly_chart(analytics.importance_fig(r), width="stretch", key="ml-importance")
            if r["task"] == "classification":
                b.plotly_chart(analytics.confusion_fig(r), width="stretch", key="ml-confusion")
                roc = analytics.roc_fig(r)
                if roc: a.plotly_chart(roc, width="stretch", key="ml-roc")
            else:
                b.plotly_chart(analytics.actual_vs_pred_fig(r), width="stretch", key="ml-actual-predicted")
            lf = analytics.loss_fig(r)
            if lf: b.plotly_chart(lf, width="stretch", key="ml-loss")
            st.download_button("⬇️ Feature importance (PNG, Matplotlib)", analytics.matplotlib_importance(r), "feature_importance.png", "image/png")

            st.divider()
            st.subheader("📊 15-Graph Analysis Gallery")
            num = df.select_dtypes("number").columns.tolist()
            cat = df.select_dtypes(exclude="number").columns.tolist()
            g1, g2 = st.columns(2)
            g1.plotly_chart(analytics.correlation_heatmap(df), width="stretch", key="gallery-correlation")
            g2.plotly_chart(analytics.importance_fig(r), width="stretch", key="gallery-importance")
            g1, g2 = st.columns(2)
            g1.plotly_chart(analytics.actual_vs_pred_fig(r), width="stretch", key="gallery-actual-predicted")
            g2.plotly_chart(analytics.residual_fig(r), width="stretch", key="gallery-residual")
            g1, g2 = st.columns(2)
            g1.plotly_chart(analytics.actual_distribution_fig(r), width="stretch", key="gallery-actual-distribution")
            g2.plotly_chart(analytics.predicted_distribution_fig(r), width="stretch", key="gallery-predicted-distribution")
            g1, g2 = st.columns(2)
            g1.plotly_chart(analytics.residual_distribution_fig(r), width="stretch", key="gallery-residual-distribution")
            if r["task"] == "classification":
                g2.plotly_chart(analytics.confusion_fig(r), width="stretch", key="gallery-confusion")
            elif analytics.loss_fig(r):
                g2.plotly_chart(analytics.loss_fig(r), width="stretch", key="gallery-loss")
            else:
                g2.plotly_chart(analytics.actual_vs_pred_fig(r), width="stretch", key="gallery-actual-predicted-fallback")
            g1, g2 = st.columns(2)
            if len(num) > 0:
                g1.plotly_chart(analytics.chart_from_spec(df, {"chart": "hist", "x": num[0], "title": f"Distribution: {num[0]}"}), width="stretch", key="gallery-histogram")
            if len(num) > 0:
                g2.plotly_chart(analytics.chart_from_spec(df, {"chart": "box", "y": num[0], "title": f"Box plot: {num[0]}"}), width="stretch", key="gallery-boxplot")
            g1, g2 = st.columns(2)
            if len(num) > 1:
                g1.plotly_chart(analytics.chart_from_spec(df, {"chart": "scatter", "x": num[0], "y": num[1], "title": f"{num[0]} vs {num[1]}"}), width="stretch", key="gallery-scatter")
            date_col = analytics.find_date_col(df)
            if date_col and len(num) > 0:
                g2.plotly_chart(analytics.trend_fig(df, num[0]), width="stretch", key="gallery-trend")
            elif len(cat) > 0:
                g2.plotly_chart(analytics.chart_from_spec(df, {"chart": "bar", "x": cat[0], "y": num[0] if num else None, "title": f"{cat[0]} analysis"}), width="stretch", key="gallery-category-analysis")
            g1, g2 = st.columns(2)
            if len(cat) > 0:
                g1.plotly_chart(analytics.chart_from_spec(df, {"chart": "bar", "x": cat[0], "title": f"{cat[0]} count"}), width="stretch", key="gallery-category-count")
            if len(num) > 1:
                matrix = analytics.scatter_matrix_fig(df, num[:5])
                g2.plotly_chart(matrix if matrix is not None else analytics.chart_from_spec(df, {"chart": "scatter", "x": num[0], "y": num[1], "title": "Feature relationship"}), width="stretch", key="gallery-scatter-matrix")
            g1, g2 = st.columns(2)
            if len(cat) > 0:
                g1.plotly_chart(analytics.pie_chart_fig(df, cat[0]), width="stretch", key="gallery-category-pie")

# ---------------- RAG ----------------
with tabs[3]:
    files = st.file_uploader("Add documents (PDF / TXT / MD)", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if files and st.button("Index documents"):
        with st.spinner("Chunking, embedding, upserting..."):
            try:
                n = sum(kb.ingest(f.name, read_file(f.name, f.read())) for f in files)
                st.success(f"Indexed {n} chunks into {kb.backend}")
            except Exception as e:
                st.error(f"Indexing failed: {e}")
    question = st.text_input("Ask your documents")
    retrieval_cols = st.columns(2)
    retrieval_k = retrieval_cols[0].slider("Maximum passages", 1, 10, 5, key="rag-top-k")
    minimum_score = retrieval_cols[1].slider(
        "Minimum relevance score",
        -1.0,
        1.0,
        0.0,
        0.05,
        key="rag-min-score",
        help="Higher values keep only closer matches. Score ranges can vary by vector backend.",
    )
    if question:
        try:
            res = kb.answer(llm, question, k=retrieval_k, min_score=minimum_score)
            st.markdown(res["answer"])
            st.download_button(
                "Download answer with citations (Markdown)",
                res["answer"] + (
                    "\n\n## Sources\n" + "\n".join(
                        f"- [{source['source']}] (score {source['score']})" for source in res["sources"]
                    ) if res["sources"] else ""
                ),
                "knowledge_answer.md",
                "text/markdown",
                key="download-rag-answer",
            )
            if res["sources"]:
                st.dataframe(
                    pd.DataFrame([
                        {"source": source["source"], "score": source["score"], "passage": source["text"]}
                        for source in res["sources"]
                    ]),
                    hide_index=True,
                    width="stretch",
                )
            for i, s in enumerate(res["sources"], 1):
                with st.expander(f"[{i}] {s['source']} · score {s['score']}"):
                    st.write(s["text"])
        except Exception as e:
            st.error(str(e))

# ---------------- Agent workflow ----------------
with tabs[4]:
    if df is None:
        st.info("Load data first.")
    else:
        goal = st.text_area("Business goal", "Why are customers churning, and what should we do about it?")
        tgt = st.selectbox("Prediction target (optional)", [""] + list(df.columns), key="wf_target")
        if st.button("🧭 Run autonomous workflow", type="primary"):
            with st.spinner("Agents are working..."):
                ss.run = build_graph(llm, kb).invoke({"df": df, "question": goal, "target": tgt})
        run = ss.run
        if run:
            with st.expander("Agent execution log", expanded=True):
                for line in run["log"]:
                    st.write("✅", line)
            if run.get("ml"):
                st.plotly_chart(analytics.importance_fig(run["ml"]), width="stretch", key="workflow-importance")
            st.markdown(run["report"])
            st.download_button(
                "Download workflow report",
                run["report"],
                "intellisphere_report.md",
                "text/markdown",
                key="download-workflow-report",
            )
            st.download_button(
                "Download workflow execution summary (JSON)",
                json.dumps({
                    "plan": run.get("plan"),
                    "log": run.get("log"),
                    "profile": run.get("profile"),
                    "metrics": run.get("ml", {}).get("metrics") if run.get("ml") else None,
                    "best_model": run.get("ml", {}).get("best") if run.get("ml") else None,
                    "report": run.get("report"),
                }, indent=2, default=str),
                "workflow_summary.json",
                "application/json",
                key="download-workflow-summary",
            )
            st.divider()
            st.subheader("👤 Human approval")
            fb = st.text_input("Feedback for the report (optional)")
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve"):
                st.success("Approved. Report finalized.")
                st.download_button("Download report (.md)", run["report"], "intellisphere_report.md")
            if c2.button("🔁 Request changes") and fb:
                try:
                    run["report"] = revise_report(llm, run["report"], fb); st.rerun()
                except LLMUnavailable as e:
                    st.error(str(e))
