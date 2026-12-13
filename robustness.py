"""Frozen v2. Read only the original runtime, never the training pipeline."""

import argparse
import json
import re
import sqlite3
import subprocess
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import lab
from audit_v1 import require

ROOT = Path("v2")
ARMS = ("original", "prompt", "adapted")


def fixtures():
    files = {}
    cases = []

    def add(name, kind, q, starts):
        cases.append(
            {
                "id": f"{name}-{kind}",
                "category": kind,
                "question": q,
                "starts": starts,
                "path": name + (".py" if name + ".py" in files else ".md"),
            }
        )

    for name, h1, b1, h2, b2, direct, para, broad, missing in json.loads(
        (ROOT / "cases.json").read_text()
    ):
        flip = len(files) % 2
        sections = [f"# {h1}\n{b1}\n", f"# {h2}\n{b2}\n"]
        files[name + ".md"] = sections[flip] + sections[1 - flip]
        add(name, "direct", direct, [1 + 2 * flip])
        add(name, "paraphrase", para, [3 - 2 * flip])
        add(name, "ambiguous", broad, [1, 3])
        add(name, "absent", missing, [])
    for name, expr, q, *missing in json.loads((ROOT / "code.json").read_text()):
        arg = re.search(
            r"\b(degrees|glyphs|silt|ounces|lumen|charge|skein|rune)\b", expr
        )[0]
        files[name + ".py"] = f"def {name}({arg}):\n    return {expr}\n"
        add(name, "code", q, [1])
        if missing:
            add(name, "absent", missing[0], [])
    require(
        Counter(c["category"] for c in cases)
        == {"direct": 12, "paraphrase": 12, "code": 8, "ambiguous": 12, "absent": 16},
        "case counts",
    )
    for field in ("id", "question"):
        require(
            len({tuple(re.findall(r"\w+", c[field].lower())) for c in cases}) == 60,
            "duplicate",
        )
    return files, cases


def prepare(tmp, ev):
    files, cases = fixtures()
    src = tmp / "sources"
    src.mkdir()
    for path, body in files.items():
        (src / path).write_text(body)
    db = tmp / "index.sqlite"
    ev.index(src, db)
    with closing(sqlite3.connect(db)) as conn:
        mapping = {
            (path, start): pid
            for path, start, pid in conn.execute(
                "SELECT path,start,id FROM passages WHERE end=start+1"
            )
        }
    require(len(mapping) == 32, "unexpected passage layout")
    for c in cases:
        c["groups"] = [[mapping[c["path"], n]] for n in c["starts"]]
    return db, cases, set(mapping.values())


def run(arm):
    path = ROOT / f"{arm}.json"
    require(not path.exists(), "Use a clean reproduction directory")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        ev = lab.assistant(tmp)
        db, cases, known = prepare(tmp, ev)
        transform = str
        if arm != "original":
            import model

            net, tok = model.load(
                model.BASE if arm == "prompt" else Path(".local/merged")
            )

            def transform(q):
                return model.rewrite(net, tok, q)

        ev.candidates(db, transform("How does clear_buffer work?"))
        rows = lab.measure(cases, db, known, ev, transform)["rows"]
        with path.open("x") as f:
            json.dump({"arm": arm, "rows": rows}, f, indent=2)
            f.write("\n")


def summarize(arm, report, cases, db, ev):
    rows = report["rows"]
    require(
        report["arm"] == arm
        and [(r["repeat"], r["id"]) for r in rows]
        == [(i, c["id"]) for i in range(3) for c in cases],
        "arm or case mismatch",
    )
    for i, r in enumerate(rows):
        c = cases[i % 60]
        q = r["query"]
        require(
            q and not r["error"] and r["ms"] > 0 and r["category"] == c["category"],
            "invalid observation",
        )
        require(
            q == rows[i % 60]["query"] and (arm != "original" or q == c["question"]),
            "unstable or changed input",
        )
        hits = [h["id"] for h in ev.candidates(db, q)]
        require(hits == r["hits"], "rank mismatch")
        scores = ev.score(c["groups"], hits)
        require(
            {k: r[k] for k in ("r1", "r3", "r5", "mrr10") if k in r} == scores,
            "metric mismatch",
        )
    first = rows[:60]
    clear = [r for r in first if r["category"] in ("direct", "paraphrase", "code")]
    ambiguous = [r for r in first if r["category"] == "ambiguous"]
    return {
        "clear": {k: ev.summarize(clear)[k] for k in ("r1", "r3", "r5", "mrr10")},
        "categories": {
            k: sum(r["r3"] for r in clear if r["category"] == k)
            for k in ("direct", "paraphrase", "code")
        },
        "hits": [r["id"] for r in clear if r["r3"]],
        "both": [r["id"] for r in ambiguous if r["r3"] == 1],
        "partial": [r["id"] for r in ambiguous if r["r3"] == 0.5],
        "exposure": [r["id"] for r in first if r["category"] == "absent" and r["hits"]],
        "timing": {k: ev.summarize(rows)[k] for k in ("p50_ms", "p95_ms")},
    }


def decide(stats):
    a = stats["adapted"]
    checks = {
        "recall": a["clear"]["r3"] >= 0.85,
        "recall5": a["clear"]["r5"] >= 0.90,
        "mrr": a["clear"]["mrr10"] >= 0.70,
        "latency": a["timing"]["p95_ms"] <= 1000,
        "ambiguity": len(a["both"]) >= 9,
        "exposure": len(a["exposure"]) <= 2,
    }
    pairs = {}
    for arm in ("original", "prompt"):
        b = stats[arm]
        wins = sorted(set(a["hits"]) - set(b["hits"]))
        losses = sorted(set(b["hits"]) - set(a["hits"]))
        pairs[arm] = {"wins": wins, "losses": losses}
        checks[arm + "_gain"] = len(wins) - len(losses) >= 2
        checks[arm + "_direct"] = a["categories"]["direct"] >= b["categories"]["direct"]
        checks[arm + "_ambiguity"] = len(a["both"]) >= len(b["both"])
        checks[arm + "_exposure"] = len(a["exposure"]) <= len(b["exposure"])
    return {
        "stats": stats,
        "paired": pairs,
        "checks": checks,
        "advance": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=(*ARMS, "score"))
    action = parser.parse_args().action
    for manifest in ["freeze.sha256", "v2/freeze.sha256"]:
        subprocess.run(["sha256sum", "--quiet", "-c", manifest], check=True)
    if action != "score":
        if action != "original":
            subprocess.run(
                [
                    "sha256sum",
                    "--quiet",
                    "-c",
                    "model.sha256" if action == "prompt" else "results/export.sha256",
                ],
                check=True,
            )
        run(action)
    else:
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            ev = lab.assistant(tmp)
            db, cases, _ = prepare(tmp, ev)
            stats = {
                arm: summarize(
                    arm, json.loads((ROOT / f"{arm}.json").read_text()), cases, db, ev
                )
                for arm in ARMS
            }
            print(json.dumps(decide(stats), indent=2))


if __name__ == "__main__":
    main()
