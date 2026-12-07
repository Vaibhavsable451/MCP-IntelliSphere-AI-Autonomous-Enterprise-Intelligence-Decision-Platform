"""FastAPI backend: uvicorn app.api:app --reload"""
import io
import json
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from .agents import build_graph
from .llm import LLM
from .ml_engine import detect_anomalies, profile, quality_report
from .rag import KnowledgeBase, read_file

app = FastAPI(title="IntelliSphere AI API", version="1.0")
llm, kb = LLM(), KnowledgeBase()


@app.get("/health")
def health():
    return {"status": "ok", "llm_providers": llm.providers, "vector_backend": kb.backend}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    return {"chunks": kb.ingest(file.filename, read_file(file.filename, await file.read()))}


@app.post("/ask")
def ask(question: str = Form(...)):
    r = kb.answer(llm, question)
    return {"answer": r["answer"], "sources": [{"source": s["source"], "score": s["score"]} for s in r["sources"]]}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), question: str = Form(...), target: str = Form("")):
    df = pd.read_csv(io.BytesIO(await file.read()))
    out = build_graph(llm, kb).invoke({"df": df, "question": question, "target": target})
    ml = out.get("ml")
    return {"plan": out["plan"], "log": out["log"], "metrics": ml["metrics"] if ml else None,
            "best_model": ml["best"] if ml else None, "report": out["report"]}


@app.post("/profile")
async def dataset_profile(file: UploadFile = File(...)):
    df = pd.read_csv(io.BytesIO(await file.read()))
    quality = quality_report(df)
    return {
        "profile": profile(df),
        "quality": {key: value for key, value in quality.items() if key != "details"},
        "columns": quality["details"].to_dict(orient="records"),
    }


@app.post("/anomalies")
async def dataset_anomalies(file: UploadFile = File(...), contamination: float = Form(0.05)):
    if not 0.01 <= contamination <= 0.2:
        raise HTTPException(status_code=422, detail="contamination must be between 0.01 and 0.2")
    df = pd.read_csv(io.BytesIO(await file.read()))
    result = detect_anomalies(df, contamination)
    flagged = result[result["anomaly"]]
    if "anomaly_score" in flagged:
        flagged = flagged.sort_values("anomaly_score", ascending=False)
    return {
        "scanned": len(result),
        "flagged": len(flagged),
        "contamination": contamination,
        "records": json.loads(flagged.head(100).to_json(orient="records", date_format="iso")),
    }
