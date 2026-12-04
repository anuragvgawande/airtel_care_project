"""part_a_ingest.py - fetch every ticket from the (fake) API politely."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5  # give up after 5 failures in a row on one page


class ApiError(RuntimeError):
    """Raised on 400 / 401 (no retry). Carries the status code."""

    def __init__(self, status_code):
        super().__init__("API refused the request, status %d" % status_code)
        self.status_code = status_code


def _new_stats():
    return {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }


def _auth_headers():
    # The token is read from the environment; never print or log it.
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def _get_page(api, page, per_page, headers, sleep, stats):
    """Ask for one page. Retry politely on 429 and timeouts."""
    failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= MAX_FAILURES:
                raise RuntimeError("Too many timeouts on page %d" % page)
            wait = 2 ** (failures - 1)  # 1, 2, 4 ...
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (400, 401):
                raise ApiError(resp.status_code)  # do not retry
            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= MAX_FAILURES:
                    raise RuntimeError("Too many 429 answers on page %d" % page)
                retry_after = resp.headers.get("Retry-After")  # exact key
                if retry_after is not None:
                    wait = int(float(retry_after))
                else:
                    wait = 2 ** (failures - 1)
            else:
                raise RuntimeError("Unexpected status %d" % resp.status_code)
        stats["simulated_wait_seconds"] += wait
        sleep(wait)  # every wait goes through sleep()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Return (rows, stats). rows has repeated ticket_ids removed."""
    stats = _new_stats()
    headers = _auth_headers()
    raw = []
    page = 1
    while True:
        data = _get_page(api, page, per_page, headers, sleep, stats)
        if not data:  # first empty page: stop
            break
        stats["pages_with_data"] += 1
        raw.extend(data)
        page += 1

    seen, rows = set(), []
    for r in raw:
        if r["ticket_id"] not in seen:  # keep the first copy
            seen.add(r["ticket_id"])
            rows.append(r)

    stats["raw_rows_fetched"] = len(raw)
    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = len(raw) - len(rows)
    return rows, stats


def probe_auth_failure():
    """Call a fresh API once WITHOUT the header and see what happens."""
    api = MockTicketAPI()
    try:
        _get_page(api, 1, 50, {}, lambda s: None, _new_stats())
        status = None
    except ApiError as err:
        status = err.status_code
    retried = api.calls > 1
    return status, retried


def write_ingest_report(stats, path="outputs/ingest_report.json"):
    status, retried = probe_auth_failure()
    keys = [
        "raw_rows_fetched", "unique_tickets", "duplicates_removed",
        "api_calls", "pages_with_data", "rate_limited_429", "timeouts",
        "simulated_wait_seconds",
    ]
    report = {k: stats[k] for k in keys}
    report["auth_failure_status"] = status
    report["auth_failure_retried"] = retried
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    api = MockTicketAPI()
    rows, stats = fetch_all(api, sleep=lambda s: None)  # nothing really sleeps
    report = write_ingest_report(stats)
    print(report)


if __name__ == "__main__":
    main()