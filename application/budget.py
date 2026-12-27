"""Highest resolution each attention reaches under a latency budget."""


def pick_resolutions(records: list, budget_ms: float) -> dict:
    """records: latency results of one model. Returns {attention label: record} for the largest
    resolution whose mean latency is at most `budget_ms`; an attention that never fits is absent."""
    best = {}
    for r in records:
        if r["status"] != "ok" or r["latency_ms"]["mean"] > budget_ms:
            continue
        label = r["attention"]
        if label not in best or r["tokens"] > best[label]["tokens"]:
            best[label] = r
    return best
