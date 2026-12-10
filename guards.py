"""guards.py - guard rails for customer input, and a rate limiter."""
import os
import re

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7,}", re.DOTALL)       # any character 8 or more times in a row


def guard(text):
    """The first matching decision, checked in this order."""
    text = "" if text is None else str(text)
    if not text.strip():
        return "empty"
    if len(text) > 300:                               # as typed, before trimming
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """At most max_calls allowed calls in any window of window_seconds."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        # count the ALLOWED calls with a timestamp in the half-open interval (t - window, t]
        recent = [t for t in self.allowed_times
                  if timestamp - self.window_seconds < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_times.append(timestamp)      # a denied call is not counted
            return True
        return False


def main():
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for test_id, text, expected in zip(tests["test_id"], tests["text"], tests["expected"]):
        got = guard(text)
        rows.append({"test_id": test_id, "expected": expected, "got": got,
                     "pass": got == expected})
    results = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    results.to_csv("outputs/guard_results.csv", index=False)
    print(results.to_string(index=False))
    print("guard tests passed: %d of %d" % (results["pass"].sum(), len(results)))

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = list(range(12)) + [59, 60, 61, 70]
    limits = pd.DataFrame({
        "index": range(len(timestamps)),
        "timestamp": timestamps,
        "allowed": [limiter.allow(t) for t in timestamps],
    })
    limits.to_csv("outputs/rate_limit_results.csv", index=False)
    print(limits.to_string(index=False))


if __name__ == "__main__":
    main()