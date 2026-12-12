"""Audit raw measurements before any decision."""

import json
import tempfile
from pathlib import Path
from statistics import mean

from dataset import generate, prepare
from lab import assistant


def read(split, arm):
    report = json.loads(Path(f"results/{split}-{arm}.json").read_text())
    cases = [c for c in generate()[1] if c["split"] == split]
    rows = report["rows"]
    if (report["split"], report["arm"]) != (split, arm) or [
        (r["repeat"], r["id"]) for r in rows
    ] != [(i, c["id"]) for i in range(3) for c in cases]:
        raise ValueError("Incomplete or misaligned report")
    first = {r["id"]: r for r in rows if r["repeat"] == 0}
    for r in rows:
        if r["error"] or any(r[k] != first[r["id"]][k] for k in ("hits", "query")):
            raise ValueError("Failure or unstable output")
    return report, first


def pilot():
    data = json.loads(Path("results/probe.json").read_text())
    report, rows = read("validation", "prompt")
    if (
        not data["changed_weights"]
        or data["merged"] != data["reloaded"]
        or report["overall"]["p95_ms"] > 1000
    ):
        raise ValueError("Probe or latency gate failed")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        ev = assistant(tmp)
        db, cases, _ = prepare(tmp, ev.index)
        recoverable = []
        for c in cases:
            if c["split"] == "validation" and rows[c["id"]].get("r3") == 0:
                ids = [h["id"] for h in ev.candidates(db, c["target"])]
                if ev.score(c["groups"], ids)["r3"]:
                    recoverable.append(c["id"])
    if len(recoverable) < 2:
        raise ValueError("Insufficient headroom")
    return recoverable


def decide():
    adapted, a = read("held", "adapted")
    pos = [k for k in a if "r3" in a[k]]
    neg = set(a) - set(pos)
    if (len(pos), len(neg)) != (80, 20):
        raise ValueError("Invalid denominators")
    metrics = adapted["overall"]
    checks = {
        "recall3": metrics["r3"] >= 0.85,
        "recall5": metrics["r5"] >= 0.9,
        "mrr": metrics["mrr10"] >= 0.7,
        "latency": metrics["p95_ms"] <= 1000,
        "memory": adapted["cuda_allocated_mib"] <= 4096,
    }
    paired = {}
    for arm in ("original", "prompt"):
        _, b = read("held", arm)
        wins = [k for k in pos if a[k]["r3"] > b[k]["r3"]]
        losses = [k for k in pos if a[k]["r3"] < b[k]["r3"]]
        paired[arm] = {
            "wins": wins,
            "losses": losses,
            "ties": len(pos) - len(wins) - len(losses),
        }
        checks[arm + "_gain"] = len(wins) - len(losses) >= 4
        checks[arm + "_exact"] = (
            sum(a[k]["r3"] - b[k]["r3"] for k in pos if a[k]["category"] == "exact")
            >= -1
        )
        checks[arm + "_mrr"] = mean(a[k]["mrr10"] - b[k]["mrr10"] for k in pos) >= -0.02
        checks[arm + "_absent"] = (
            sum(bool(a[k]["hits"]) - bool(b[k]["hits"]) for k in neg) <= 0
        )
    return {"paired": paired, "checks": checks, "advance": all(checks.values())}


if __name__ == "__main__":
    print(json.dumps(decide(), indent=2))
