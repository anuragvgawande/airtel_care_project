"""part_e_extract.py - extract a checked form from each ticket, retrying with feedback."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

# the ticket's own category mapped to an issue_type
CATEGORY_TO_ISSUE = {
    "billing": "billing", "router": "technical", "roaming": "technical",
    "sim": "technical", "cancellation": "cancellation", "other": "other",
}


def extract(ticket_id, text, max_attempts):
    """Try up to max_attempts times. Returns a dict describing the outcome."""
    feedback = ""
    prompt_chars = 0
    reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as err:
            reason, problem = "parse", str(err)
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                        "prompt_chars": prompt_chars, "result": result}
            reason, problem = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: " + problem
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason,
            "prompt_chars": prompt_chars, "result": None}


def run_sample(sample, max_attempts):
    outcomes = []
    for row in sample.itertuples():
        outcome = extract(row.ticket_id, clean_for_prompt(row.text), max_attempts)
        outcome["ticket_id"] = row.ticket_id
        outcome["category"] = row.category
        outcomes.append(outcome)
    return outcomes


def main():
    sample = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    os.makedirs("outputs", exist_ok=True)

    tradeoff, kept = [], None
    for max_attempts in (1, 2, 3):
        outcomes = run_sample(sample, max_attempts)
        accepted = sum(o["status"] == "accepted" for o in outcomes)
        tradeoff.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": len(outcomes) - accepted,
            "mean_attempts": round(sum(o["attempts"] for o in outcomes) / 300, 4),
            "prompt_chars": sum(o["prompt_chars"] for o in outcomes),
        })
        if max_attempts == 2:
            kept = outcomes
    pd.DataFrame(tradeoff).to_csv("outputs/extraction_tradeoff.csv", index=False)
    print(pd.DataFrame(tradeoff).to_string(index=False))

    rows = []
    for o in kept:
        accepted = o["status"] == "accepted"
        rows.append({
            "ticket_id": o["ticket_id"], "status": o["status"], "attempts": o["attempts"],
            "failure_reason": o["failure_reason"],
            "issue_type": o["result"]["issue_type"] if accepted else "",
            "urgency": o["result"]["urgency"] if accepted else "",
        })
    results = pd.DataFrame(rows)
    results.to_csv("outputs/extraction_results.csv", index=False)
    print(results["status"].value_counts().to_dict(),
          results.loc[results["status"] == "rejected", "failure_reason"].value_counts().to_dict(),
          results.loc[results["status"] == "accepted", "attempts"].value_counts().to_dict())

    before = int(sample["text"].str.len().sum())
    after = int(sample["text"].map(clean_for_prompt).str.len().sum())
    cleaning = {"chars_before": before, "chars_after": after,
                "reduction_pct": round(100 * (before - after) / before, 2)}
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning, f, indent=2)
    print(cleaning)

    accepted_rows = [o for o in kept if o["status"] == "accepted"]
    agree = sum(o["result"]["issue_type"] == CATEGORY_TO_ISSUE[o["category"]]
                for o in accepted_rows)
    quality = {"accepted": len(accepted_rows),
               "issue_type_agreement": round(agree / len(accepted_rows), 4)}
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)
    print(quality)


if __name__ == "__main__":
    main()