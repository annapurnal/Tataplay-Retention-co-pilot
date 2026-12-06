"""Generate validated, policy-grounded retention briefs."""

import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel
from pydantic import ValidationError
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from features import build_feature_row
from llm_client import call_llm
from rag import build_collection, retrieve


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the language model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(probability):
    """Convert a churn probability into a risk band."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def required_action(risk_band, tenure_months, failed_recharges):
    """Return the exact rule-derived action."""
    if risk_band == "High" and failed_recharges >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if risk_band == "High" and tenure_months >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def parse_retry(messages, parser, subscriber_id, expected_band):
    """Parse and retry a retention brief up to three attempts."""
    record = None
    for attempt in range(1, 4):
        reply = call_llm(messages)
        try:
            record = parser.parse(reply)
            if record.subscriber_id != subscriber_id:
                raise ValueError("subscriber_id does not match the requested subscriber")
            if record.risk_band != expected_band:
                raise ValueError("risk_band does not match the calculated risk band")
            if record.policy_source != "retention_offers_policy.txt":
                raise ValueError("policy_source is not retention_offers_policy.txt")
            return record, attempt
        except (OutputParserException, ValidationError, ValueError) as exc:
            if attempt < 3:
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "user",
                    "content": f"VALIDATION ERROR: {exc}",
                })
    return None, 3


def get_segment(subscriber_id):
    """Read one subscriber segment name."""
    segments = pd.read_csv("outputs/segments.csv")
    matches = segments.loc[
        segments["subscriber_id"] == subscriber_id,
        "segment_name",
    ]
    if matches.empty:
        raise ValueError(f"No segment found for {subscriber_id}")
    return str(matches.iloc[0])


def get_tenure_and_failures(subscriber_id):
    """Read tenure and six-month failed recharge count with SQL."""
    conn = sqlite3.connect("data/tataplay.db")
    row = conn.execute(
        """
        SELECT s.tenure_months,
               COALESCE(SUM(CASE WHEN r.status = 'failed'
                                 AND date(r.recharge_date) BETWEEN '2025-10-01'
                                                               AND '2026-03-31'
                                THEN 1 ELSE 0 END), 0) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r ON r.subscriber_id = s.subscriber_id
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
        """,
        (subscriber_id,),
    ).fetchone()
    conn.close()
    if row is None:
        raise ValueError(f"No subscriber data found for {subscriber_id}")
    return int(row[0]), int(row[1])


def build_brief(subscriber_id):
    """Build one validated retention brief for a subscriber."""
    priority = pd.read_csv("outputs/retention_priority.csv")
    matches = priority.loc[priority["subscriber_id"] == subscriber_id]
    if matches.empty:
        raise ValueError(f"No priority record for {subscriber_id}")
    saved_probability = float(matches.iloc[0]["churn_probability"])

    feature_row = build_feature_row(subscriber_id)
    feature_row = feature_row.replace({None: np.nan}).fillna(np.nan)
    model = joblib.load("outputs/churn_model.joblib")
    rescored_probability = float(model.predict_proba(feature_row)[:, 1][0])
    assert round(saved_probability, 4) == round(rescored_probability, 4), (
        subscriber_id,
        saved_probability,
        rescored_probability,
    )

    band = risk_band(saved_probability)
    tenure, failures = get_tenure_and_failures(subscriber_id)
    segment = get_segment(subscriber_id)

    collection, _ = build_collection()
    query = (
        f"retention offer for a {band} risk subscriber with "
        f"{tenure} months tenure and {failures} failed recharges"
    )
    matches = retrieve(collection, query, k=3)
    context = "\n\n".join(
        f"[{match['source']}]\n{match['text']}" for match in matches
    )
    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failures}\n"
        f"segment: {segment}\n\n"
        "POLICY CONTEXT:\n"
        f"{context}"
    )
    system_message = (
        "RETENTION BRIEF. Reply with one JSON object only. "
        "Use only the policy context and include subscriber_id, risk_band, "
        "recommended_action, and policy_source."
    )
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    brief, attempts = parse_retry(
        messages,
        parser,
        subscriber_id,
        band,
    )
    if brief is None:
        raise RuntimeError(f"Could not validate brief for {subscriber_id}")

    action = required_action(band, tenure, failures)
    # The mock returns policy-exact wording. Override the action only if
    # the model's text does not contain the required rule result.
    if action not in brief.recommended_action:
        brief.recommended_action = action
    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError(f"Invalid policy source for {subscriber_id}")

    return {
        "subscriber_id": subscriber_id,
        "churn_probability": saved_probability,
        "rescored_probability": rescored_probability,
        "risk_band": band,
        "tenure_months": tenure,
        "failed_recharges_6m": failures,
        "segment": segment,
        "brief": brief.model_dump(),
        "attempts": attempts,
    }


def main():
    """Write 15 retention briefs and print summary counts."""
    mock_llm.reset()
    priority = pd.read_csv("outputs/retention_priority.csv")
    os.makedirs("outputs", exist_ok=True)
    valid = 0
    bands = {}
    actions = {}

    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as output:
        for subscriber_id in priority["subscriber_id"].astype(str).head(15):
            result = build_brief(subscriber_id)
            output.write(json.dumps(result) + "\n")
            valid += 1
            band = result["risk_band"]
            action = result["brief"]["recommended_action"]
            bands[band] = bands.get(band, 0) + 1
            actions[action] = actions.get(action, 0) + 1

    print("Valid briefs:", valid)
    print("Risk bands:", bands)
    print("Recommended actions:", actions)


if __name__ == "__main__":
    main()
