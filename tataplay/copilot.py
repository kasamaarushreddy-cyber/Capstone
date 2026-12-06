"""copilot.py -- Part D task 5: the Retention Copilot (SQL facts -> re-score -> segment -> retrieve policy -> validated brief)."""
import glob
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import llm_client as lc
import mock_llm
from features import build_features, to_model_frame

DB = os.path.join("data", "tataplay.db")
POLICY_FILES = {os.path.basename(p) for p in glob.glob(os.path.join("data", "policies", "*.txt"))}
MAX_RETRIES = 2
SYSTEM = ("RETENTION BRIEF. You write a retention brief for the retention desk. Reply with one JSON object only, with keys "
          "subscriber_id, risk_band, recommended_action, policy_source. Use only the policy context provided.")


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the model."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)
_model = None
_index = None


def model():
    """Load outputs/churn_model.joblib once."""
    global _model
    if _model is None:
        _model = joblib.load("outputs/churn_model.joblib")
    return _model


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, n_failed):
    """The rule verifiable from the retention policy text."""
    if band == "High" and n_failed >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if band == "High" and tenure >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def read_db(sid):
    """Read tenure and failed-recharge count with SQL, plus the full feature row built by features.build_features."""
    con = sqlite3.connect(DB)
    row = con.execute(
        "SELECT s.tenure_months, COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) "
        "FROM subscribers s LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id AND r.recharge_date <= '2026-03-31' "
        "WHERE s.subscriber_id = ? GROUP BY s.subscriber_id", (sid,)).fetchone()
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", con, params=(sid,))
    con.close()
    feat = build_features(subs, rech)
    assert int(feat.n_failed_6m.iloc[0]) == int(row[1]), "SQL and feature-builder disagree on failed recharges"
    return int(row[0]), int(row[1]), feat


def get_retrieve():
    """Lazy 400/60 policy index."""
    global _index
    if _index is None:
        import rag
        _index = rag.Index(400, 60)
    return _index.retrieve


def build_brief(subscriber_id, file_prob=None, retrieve=None):
    """Build and validate the retention brief for one subscriber; returns a dict with the facts and the brief."""
    retrieve = retrieve or get_retrieve()
    tenure, n_failed, feat = read_db(subscriber_id)
    rescored = float(model().predict_proba(to_model_frame(feat))[:, 1][0])
    if file_prob is None:
        file_prob = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id").churn_probability[subscriber_id]
    assert abs(file_prob - rescored) < 5e-5, f"{subscriber_id}: file {file_prob:.4f} vs re-scored {rescored:.4f}"
    band = risk_band(file_prob)
    seg = pd.read_csv("outputs/segments.csv").set_index("subscriber_id").segment_name[subscriber_id]
    q = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = retrieve(q, 3)
    ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
            f"failed_recharges_6m: {int(n_failed)}\nsegment: {seg}\n\nPOLICY CONTEXT:\n{ctx}")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    status, brief, attempts = "manual_review", None, 0
    for attempt in range(1, MAX_RETRIES + 2):
        attempts = attempt
        reply = lc.call_llm(msgs)
        try:
            b = parser.parse(reply)
            problems = []
            if b.subscriber_id != subscriber_id:
                problems.append("subscriber_id does not match the one sent")
            if b.risk_band != band:
                problems.append("risk_band does not match the one sent")
            if b.policy_source not in POLICY_FILES:
                problems.append("policy_source is not a real policy file")
            if problems:
                raise OutputParserException("; ".join(problems))
            status, brief = "valid", b
            break
        except OutputParserException as e:
            msgs = msgs + [{"role": "assistant", "content": reply}, {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return {"subscriber_id": subscriber_id, "status": status, "attempts": attempts,
            "facts": {"churn_probability": round(file_prob, 4), "risk_band": band, "tenure_months": tenure,
                      "failed_recharges_6m": n_failed, "segment": seg},
            "brief": json.loads(brief.model_dump_json()) if brief else None}


def main():
    """Run the copilot for the 15 priority subscribers and write outputs/retention_briefs.jsonl."""
    pri = pd.read_csv("outputs/retention_priority.csv")
    mock_llm.reset()
    rows = [build_brief(r.subscriber_id, r.churn_probability) for r in pri.itertuples()]
    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if r["status"] == "valid"]
    print("valid briefs:", len(ok), "of", len(rows))
    print("per risk_band:", dict(Counter(r["facts"]["risk_band"] for r in ok)))
    print("per action:", dict(Counter(r["brief"]["recommended_action"] for r in ok)))
    print("subscriber | prob | band | tenure | failed | action | rule matches | source")
    for r in ok:
        f, b = r["facts"], r["brief"]
        exp = expected_action(f["risk_band"], f["tenure_months"], f["failed_recharges_6m"])
        print(r["subscriber_id"], f["churn_probability"], f["risk_band"], f["tenure_months"], f["failed_recharges_6m"],
              b["recommended_action"], b["recommended_action"] == exp, b["policy_source"])


if __name__ == "__main__":
    main()
