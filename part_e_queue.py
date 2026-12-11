"""part_e_queue.py - two call-first queues: urgency only, and urgency plus churn risk."""
import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def load_candidates():
    """The accepted extractions with created_at, subscriber, risk band and probability."""
    extraction = pd.read_csv("outputs/extraction_results.csv")
    accepted = extraction[extraction["status"] == "accepted"][["ticket_id", "issue_type", "urgency"]]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")

    df = accepted.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["created"] = pd.to_datetime(df["created_at"])
    df["urgency_rank"] = df["urgency"].map(URGENCY_RANK)
    df["band_rank"] = df["risk_band"].map(BAND_RANK)
    return df


def build_queue(df, keys):
    """Sort on the whole key tuple (ticket_id is unique, so no tie remains) and keep 25."""
    return df.sort_values(keys).head(QUEUE_SIZE).reset_index(drop=True)


def churn_rate(queue, churned):
    """Share of the queue's DISTINCT subscribers who churned."""
    subscribers = queue["subscriber_id"].unique()
    return sum(churned[s] for s in subscribers) / len(subscribers), len(subscribers)


def main():
    df = load_candidates()
    print("accepted extractions:", len(df))

    features = pd.read_csv("outputs/subscriber_features.csv")
    churned = dict(zip(features["subscriber_id"], features["churned"]))
    base_rate = features["churned"].mean()

    urgency_only = build_queue(df, ["urgency_rank", "created", "ticket_id"])
    risk_aware = build_queue(df, ["urgency_rank", "band_rank", "created", "ticket_id"])

    only_rate, only_subscribers = churn_rate(urgency_only, churned)
    aware_rate, aware_subscribers = churn_rate(risk_aware, churned)
    evaluation = {
        "base_churn_rate": round(float(base_rate), 4),
        "urgency_only_distinct_subscribers": int(only_subscribers),
        "urgency_only_churn_rate": round(float(only_rate), 4),
        "risk_aware_distinct_subscribers": int(aware_subscribers),
        "risk_aware_churn_rate": round(float(aware_rate), 4),
        "risk_aware_lift": round(float(aware_rate / base_rate), 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }

    os.makedirs("outputs", exist_ok=True)
    columns = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[columns].to_csv("outputs/priority_queue.csv", index=False)
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print(evaluation)
    print("risk-aware queue rows:", len(risk_aware),
          "| urgencies:", risk_aware["urgency"].value_counts().to_dict(),
          "| bands:", risk_aware["risk_band"].value_counts().to_dict())
    print(risk_aware[columns].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
    