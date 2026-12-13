"""Read-only decision gate. Rebuild decisions from the recorded observations."""

import json
import math
import subprocess
import tempfile
from pathlib import Path
from statistics import mean

import dataset
import gate
import lab
import robustness as v2
from audit_v1 import require


def finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def timings(rows):
    for row in rows:
        require(type(row["repeat"]) is int, "Invalid repeat")
        require(finite_number(row["ms"]) and row["ms"] > 0, "Invalid timing")


def v1_decision(ev, db, cases):
    """Apply the historical policy without using archived scores or summaries."""
    held = [c for c in cases if c["split"] == "held"]
    pos = [c["id"] for c in held if c["groups"]]
    neg = [c["id"] for c in held if not c["groups"]]
    exact = [c["id"] for c in held if c["category"] == "exact"]
    require((len(pos), len(neg)) == (80, 20), "Invalid denominators")
    scores = {}
    reports = {}
    for arm in v2.ARMS:
        # Frozen read checks identity, ordering, errors and repeat stability.
        report, first = gate.read("held", arm)
        reports[arm] = report
        timings(report["rows"])
        scores[arm] = {}
        for c in held:
            key = c["id"]
            r = first[key]
            require(
                r["query"] and (arm != "original" or r["query"] == c["question"]),
                "Invalid query",
            )
            hits = [h["id"] for h in ev.candidates(db, r["query"])]
            require(hits == r["hits"], "Invalid ranking")
            scores[arm][key] = {"hits": hits, **ev.score(c["groups"], hits)}
    a = scores["adapted"]
    report = reports["adapted"]
    # Pool timing across all passes. Peak allocation is a process measurement.
    observations = [
        {"ms": r["ms"], "error": None, **a[r["id"]]} for r in report["rows"]
    ]
    metrics = ev.summarize(observations)
    peak = report["cuda_allocated_mib"]
    require(finite_number(peak) and peak > 0, "Invalid peak allocation")
    checks = {
        "recall3": metrics["r3"] >= 0.85,
        "recall5": metrics["r5"] >= 0.90,
        "mrr": metrics["mrr10"] >= 0.70,
        "latency": metrics["p95_ms"] <= 1000,
        "memory": 0 < peak <= 4096,
    }
    paired = {}
    for arm in ("original", "prompt"):
        b = scores[arm]
        wins = [k for k in pos if a[k]["r3"] > b[k]["r3"]]
        losses = [k for k in pos if a[k]["r3"] < b[k]["r3"]]
        paired[arm] = {
            "wins": wins,
            "losses": losses,
            "ties": len(pos) - len(wins) - len(losses),
        }
        checks[arm + "_gain"] = len(wins) - len(losses) >= 4
        checks[arm + "_exact"] = sum(a[k]["r3"] - b[k]["r3"] for k in exact) >= -1
        checks[arm + "_mrr"] = mean(a[k]["mrr10"] - b[k]["mrr10"] for k in pos) >= -0.02
        checks[arm + "_absent"] = (
            sum(bool(a[k]["hits"]) - bool(b[k]["hits"]) for k in neg) <= 0
        )
    return {"paired": paired, "checks": checks, "advance": all(checks.values())}


def review():
    for manifest in ("v2/freeze.sha256", "freeze.sha256"):
        subprocess.run(["sha256sum", "--quiet", "-c", manifest], check=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        ev = lab.assistant(root)
        for folder in ("v1", "v2"):
            (root / folder).mkdir()
        db, cases, _ = dataset.prepare(root / "v1", ev.index)
        historical = v1_decision(ev, db, cases)
        db, cases, _ = v2.prepare(root / "v2", ev)
        stats = {}
        for arm in v2.ARMS:
            report = json.loads((v2.ROOT / f"{arm}.json").read_text())
            timings(report["rows"])
            for row in report["rows"]:
                for key in ("r1", "r3", "r5", "mrr10"):
                    if key in row:
                        require(finite_number(row[key]), "Invalid score")
            stats[arm] = v2.summarize(arm, report, cases, db, ev)
        current = v2.decide(stats)
    return {
        "recommendation": "advance to integration testing"
        if current["advance"]
        else "do not integrate",
        "robustness_v2": current,
        "historical_v1": historical,
    }


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
