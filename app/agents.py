"""LangGraph stateful workflow: plan -> profile -> ML -> retrieve -> interpret -> report (+ human feedback loop)."""
from __future__ import annotations
from typing import Any, TypedDict
from langgraph.graph import END, StateGraph
from . import ml_engine
from .llm import LLM, LLMUnavailable


class State(TypedDict, total=False):
    question: str
    df: Any
    target: str
    plan: str
    profile: dict
    ml: dict
    context: list
    insights: str
    report: str
    feedback: str
    log: list


def build_graph(llm: LLM, kb=None):
    def say(s, msg):
        return {"log": s.get("log", []) + [msg]}

    def ask(prompt, fallback):
        try:
            return llm.chat(prompt)
        except LLMUnavailable:
            return fallback

    def plan(s):
        p = ask(f"In <=5 numbered steps, plan how to answer this business question with data analysis, ML and document retrieval: {s['question']}",
                "1. Profile data  2. Train & compare models  3. Retrieve documents  4. Interpret  5. Report")
        return {"plan": p, **say(s, "Planner agent created execution plan")}

    def prof(s):
        p = ml_engine.profile(s["df"])
        return {"profile": p, **say(s, f"Profiler agent: {p['rows']} rows x {p['cols']} cols")}

    def ml(s):
        if s.get("target"):
            m = ml_engine.train_best(s["df"], s["target"])
            return {"ml": m, **say(s, f"ML agent selected {m['best']} ({m['task']}) -> {m['metrics']}")}
        return say(s, "No target selected - ML step skipped")

    def retrieve(s):
        try:
            ctx = kb.search(s["question"], 4) if kb and kb.count() else []
        except Exception as e:
            return {"context": [], **say(s, f"RAG skipped: {str(e)[:80]}")}
        return {"context": ctx, **say(s, f"RAG agent retrieved {len(ctx)} passages")}

    def interpret(s):
        m = s.get("ml")
        facts = f"Profile: {s['profile']}\n"
        if m:
            facts += (f"Task: {m['task']} target={m['target']} best={m['best']} metrics={m['metrics']}\n"
                      f"Top features: {m['importances'].head(6).round(3).to_dict()}\nLeaderboard:\n{m['leaderboard'].to_string(index=False)}\n")
        ctx = "\n".join(f"- ({c['source']}) {c['text'][:300]}" for c in s.get("context", []))
        ins = ask(f"Business question: {s['question']}\n{facts}\nDocument context:\n{ctx}\n\n"
                  "Write concise, evidence-based insights, risks and recommended actions. Do not invent numbers.",
                  facts + "\n(Add an LLM API key to .env for narrative insights.)")
        return {"insights": ins, **say(s, "Analyst agent interpreted results")}

    def report(s):
        fb = f"\nIncorporate this reviewer feedback: {s['feedback']}" if s.get("feedback") else ""
        r = ask(f"Write an executive Markdown report (Summary, Key Findings, Recommendations, Next Steps) from:\n{s['insights']}{fb}",
                "# Executive Report\n\n" + s["insights"])
        return {"report": r, **say(s, "Report agent generated executive report - awaiting human approval")}

    g = StateGraph(State)
    for n, f in [("plan", plan), ("profile", prof), ("ml", ml), ("retrieve", retrieve), ("interpret", interpret), ("report", report)]:
        g.add_node(n, f)
    g.set_entry_point("plan")
    for a, b in [("plan", "profile"), ("profile", "ml"), ("ml", "retrieve"), ("retrieve", "interpret"), ("interpret", "report")]:
        g.add_edge(a, b)
    g.add_edge("report", END)
    return g.compile()


def revise_report(llm: LLM, report: str, feedback: str) -> str:
    """Human-in-the-loop: regenerate report using reviewer feedback."""
    return llm.chat(f"Revise this report per the reviewer feedback.\n\nFEEDBACK: {feedback}\n\nREPORT:\n{report}")
