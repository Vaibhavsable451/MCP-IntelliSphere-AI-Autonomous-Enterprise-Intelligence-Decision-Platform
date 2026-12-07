<div align="center">

# 🧠 IntelliSphere AI
### Autonomous Enterprise Intelligence & Decision Platform

*Understands documents · analyzes business data · discovers hidden patterns · predicts outcomes · answers complex questions · executes multi-step workflows through AI agents.*

GitHub: [MCP-IntelliSphere-AI-Autonomous-Enterprise-Intelligence-Decision-Platform](https://github.com/Vaibhavsable451/MCP-IntelliSphere-AI-Autonomous-Enterprise-Intelligence-Decision-Platform)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agents-LangGraph-1C3C3C)
![Groq](https://img.shields.io/badge/LLM-Groq%20%C2%B7%20gpt--oss--120b-F55036)
![Gemini](https://img.shields.io/badge/Google-Gemini%20SDK-4285F4?logo=google&logoColor=white)
![Pinecone](https://img.shields.io/badge/Vector%20DB-Pinecone-000000)
![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)
![Year](https://img.shields.io/badge/edition-2026-38bdf8)

</div>

---

## 📑 Table of Contents
[Highlights](#-highlights) · [System Design](#-system-design) · [Quick Start](#-quick-start) · [API Keys](#-api-keys--configuration) · [Workflow](#-example-workflow) · [Dynamic Graphs](#-dynamic-graph-generation) · [Tech Stack](#-technology-stack) · [40 Features](#-40-feature-roadmap) · [Project Structure](#-project-structure) · [API](#-rest-api) · [Docker](#-docker) · [Roadmap](#-roadmap)

## ✨ Highlights

| | |
|---|---|
| 🤖 **Agentic workflow** | LangGraph state machine: plan → profile → ML → retrieve → interpret → report |
| 🔀 **Multi-LLM gateway** | Groq `openai/gpt-oss-120b` first, automatic fallback to Google Gemini, then OpenAI |
| 📚 **Hybrid RAG** | Google embeddings + **Pinecone** (or local ChromaDB), keyword re-ranking, source attribution |
| 📈 **AutoML** | Cross-validates Logistic/Ridge, RandomForest, GradientBoosting, XGBoost and an MLP neural net |
| 🎨 **Dynamic graphs** | Ask a question → the LLM chooses the chart → Plotly renders it (Matplotlib export too) |
| 🛡️ **Human-in-the-loop** | Approve a report or send feedback and the agent revises it |
| 🖥️ **2026 dark UI** | Streamlit glassmorphism dashboard with 5 workspaces |

## ✨ 30 New Workspace Features

**Data quality and preparation**
1. A clear dataset quality score based on missing cells and duplicate rows.
2. A per-column audit of data types, missing values, missing percentages, and unique values.
3. A missing-values chart with a helpful empty state.
4. One-click removal of duplicate rows from the active dataset.
5. Numeric missing-value imputation using mean, median, or zero.
6. Categorical missing-value imputation using the mode or a custom value.
7. Category filters with optional missing-value inclusion.
8. Numeric range filters for exploring subsets.
9. Adjustable data preview size.
10. Filtered dataset CSV and data-quality CSV downloads.

**Visualization and anomaly review**
11. One-click Auto Insight Studio that discovers useful patterns locally.
12. A strongest-numeric-relationship card with a correlation scatter plot.
13. Automatic distribution and category-composition charts.
14. A date trend and data-completeness view when the dataset supports them.
15. Selectable dimensions for the anomaly map.
16. Anomaly risk-score distribution with a marked detection boundary.
17. A ranked anomaly-record table and CSV download.

**Machine learning**
18. Configurable train/holdout split.
19. Configurable cross-validation folds.
20. Adjustable binary-classification decision threshold.
21. Per-class precision, recall, and F1 results.
22. A visual cross-validation versus holdout leaderboard.
23. Holdout predictions and class probabilities as CSV.
24. Downloadable estimator bundle with encoded feature-column metadata.

**Knowledge and workflow**
25. Configurable retrieval depth for document questions.
26. Minimum relevance-score filtering before context reaches the LLM.
27. A visible source table with passage scores and expandable excerpts.
28. Markdown answers with citations as a download.
29. Executive workflow report as a Markdown download.
30. Workflow plan, execution log, profile, metrics, and report as JSON.

## 🏗️ System Design

![IntelliSphere AI System Design](docs/system_design.png)

<details><summary>Mermaid source (renders natively on GitHub)</summary>

```mermaid
flowchart TD
    A[User / Enterprise Data] --> B[FastAPI Backend]
    B --> C[LangGraph Orchestrator]
    C --> D[Agentic AI Layer]
    C --> E[NLP & Deep Learning]
    C --> F[Machine Learning Engine]
    D --> G[LangChain + CrewAI]
    D --> H[LlamaIndex RAG]
    H --> I[Vector Database]
    I --> J[Intelligence Engine]
    E --> J
    F --> J
    J --> K[Dynamic Analytics Engine]
    J --> L[LLM Report Generation]
    K --> M[Matplotlib + Plotly]
    M --> N[Streamlit Dashboard]
    L --> N
    N --> O[Human Approval & Feedback]
```
</details>

## 🚀 Quick Start

```bash
git clone <your-repo-url> intellisphere-ai && cd intellisphere-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add your keys (see below)
streamlit run streamlit_app.py                         # UI  -> http://localhost:8501
uvicorn app.api:app --reload                           # API -> http://localhost:8000/docs
pytest -q                                              # smoke tests
```
No keys yet? The ML Lab, charts and anomaly detection work offline; the LLM and RAG features need keys.

## 🔑 API Keys & Configuration

| Variable | Purpose | Get it |
|---|---|---|
| `GROQ_API_KEY` | Primary LLM — `openai/gpt-oss-120b` | console.groq.com |
| `GOOGLE_API_KEY` | Gemini fallback LLM **and** embeddings (`google-genai` SDK) | aistudio.google.com |
| `OPENAI_API_KEY` | Optional second fallback | platform.openai.com |
| `PINECONE_API_KEY` | Vector DB (index is auto-created, 768-dim cosine) | app.pinecone.io |

Provider order is set with `LLM_PRIORITY=groq,google,openai`. Without Pinecone, ChromaDB stores vectors locally in `chroma_db/`.
Pinecone document-schema indexes are supported through the Documents API and require `pinecone>=10.0`; searchable fields are detected from the index schema.
> ⚠️ Keep keys in `.env` only. It is git-ignored — never commit or share keys.

## 🔄 Example Workflow

```
User uploads CSV → AI profiles dataset → ML models trained & compared → Agent interprets results
→ Plotly/Matplotlib generate graphs → LLM explains findings → Dashboard shows insights → Human approves
```

## 📊 Dynamic Graph Generation
Charts are generated from the question and the dataset schema (`app/analytics.py`):

- Line & time-series trend (with rolling mean) · Bar / comparison charts · Histograms & box plots
- Correlation heatmaps · Confusion matrices · ROC / AUC curves
- Feature importance · Actual vs predicted · Anomaly detection plots · Neural-network training loss curves

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Generative AI | LLMs, Groq API (`openai/gpt-oss-120b`), Google Gemini SDK, Prompt Engineering |
| RAG | Hybrid RAG (dense + keyword), Advanced RAG, GraphRAG *(planned)* |
| Frameworks | LangGraph, LangChain, LlamaIndex *(planned adapter)* |
| Multi-Agent AI | LangGraph agents · CrewAI / AutoGen *(planned)* |
| NLP | Transformers, BERT, spaCy, NLTK *(planned)* |
| Deep Learning | scikit-learn MLP now · PyTorch / TensorFlow *(planned)* |
| Machine Learning | Scikit-learn, XGBoost |
| Vector Databases | Pinecone, ChromaDB (FAISS planned) |
| Backend | FastAPI, Pydantic |
| Visualization | Plotly, Matplotlib, Seaborn |
| Frontend | Streamlit |
| Database | PostgreSQL, MongoDB, Redis *(planned)* |
| Deployment | Docker ✅ · Kubernetes, Azure *(planned)* |
| MLOps | MLflow, DVC, CI/CD *(planned)* |

## 🎯 40-Feature Roadmap
✅ = implemented in this repo · 🛣️ = planned

**A. Agentic AI & Multi-Agent Intelligence**
✅ 1 Autonomous Enterprise Intelligence Agent · 🛣️ 2 Multi-Agent Collaboration Framework · 🛣️ 3 Dynamic Agent Creation & Delegation · ✅ 4 LangGraph Stateful Workflow Engine · 🛣️ 5 CrewAI Role-Based Orchestration · ✅ 6 LLM Decision Intelligence Engine · ✅ 7 Autonomous Task Planning & Execution · ✅ 8 Human-in-the-Loop Approval

**B. Advanced RAG & Knowledge Intelligence**
🛣️ 9 Multi-Modal Document Intelligence · 🛣️ 10 GraphRAG · ✅ 11 Hybrid Search Retrieval · ✅ 12 Semantic & Contextual Retrieval · 🛣️ 13 Adaptive Chunking & Re-ranking *(fixed chunking + keyword re-rank today)* · 🛣️ 14 Query Expansion & Decomposition · 🛣️ 15 LlamaIndex Indexing · ✅ 16 Source Attribution *(hallucination detection planned)*

**C. Machine Learning & Deep Learning**
✅ 17 Automated Model Selection · ✅ 18 Predictive Intelligence Engine · ✅ 19 Neural Pattern Discovery (MLP) · 🛣️ 20 Transformer Text Understanding · ✅ 21 Neural Network Classification · 🛣️ 22 Time-Series Forecasting · ✅ 23 Anomaly & Outlier Detection · ✅ 24 Automated Model Evaluation

**D. NLP & Language Intelligence**
🛣️ 25 NER · 🛣️ 26 Document Classification · 🛣️ 27 Sentiment & Emotion · 🛣️ 28 Topic Modeling · 🛣️ 29 Semantic Similarity · 🛣️ 30 Summarization *(via LLM prompts)* · 🛣️ 31 Multilingual Understanding · 🛣️ 32 Conversational Memory

**E. Dynamic Analytics & Visualization**
✅ 33 AI Analytics Dashboard · ✅ 34 Matplotlib Visualization Engine · ✅ 35 Interactive Plotly Analytics · ✅ 36 Predictive Trend Visualization · 🛣️ 37 Model Performance Monitoring · ✅ 38 Feature Importance Visualization · ✅ 39 Correlation & Statistical Analysis · ✅ 40 AI-Generated Business Reports

## 📁 Project Structure
```
intellisphere-ai/
├── streamlit_app.py        # 2026 dark UI (5 workspaces)
├── app/
│   ├── config.py           # env settings
│   ├── llm.py              # Groq → Gemini → OpenAI gateway
│   ├── rag.py              # Pinecone / Chroma, embeddings, hybrid search
│   ├── ml_engine.py        # AutoML, anomalies, profiling
│   ├── analytics.py        # dynamic Plotly/Matplotlib graphs
│   ├── agents.py           # LangGraph workflow + human feedback
│   └── api.py              # FastAPI backend
├── docs/                   # system_design.png, architecture.mmd
├── sample_data/            # demo churn dataset + generator
├── tests/                  # pytest smoke tests
├── Dockerfile · docker-compose.yml · requirements.txt · .env.example
```

## 🔌 REST API
| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Active LLM providers & vector backend |
| POST | `/ingest` | Upload a PDF/TXT/MD into the knowledge base |
| POST | `/ask` | RAG question → answer + sources |
| POST | `/analyze` | CSV + question + target → full agent workflow & report |
| POST | `/profile` | CSV data profile, quality score, and per-column checks |
| POST | `/anomalies` | CSV anomaly summary and up to 100 flagged rows |

## 🐳 Docker
```bash
docker compose up --build      # UI :8501 · API :8000
```

## 🗺️ Roadmap
CrewAI/AutoGen multi-agent crews · GraphRAG & LlamaIndex · transformer NLP suite · forecasting · MLflow/DVC · PostgreSQL/Redis · Kubernetes on Azure.

## 📄 License
MIT — see `LICENSE`.
