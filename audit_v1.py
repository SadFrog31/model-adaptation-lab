"""Recompute v1 from raw queries, reference spans and SQLite, without gate.py."""

import hashlib
import itertools
import json
import math
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from statistics import mean, median

import dataset
import lab


def require(ok, message):
    if not ok:
        raise ValueError(message)


def overlap(cases):
    sets = {}
    for split in dataset.SPLITS:
        rows = [c for c in cases if c["split"] == split]
        values = {
            "service": {c["family"] for c in rows},
            "policy": {
                c["target"].split()[-1] for c in rows if c["category"] == "semantic"
            },
        }
        for field in ("question", "target"):

            def norm(s):
                return " ".join(re.findall(r"\w+", s.casefold()))

            values[field] = {norm(c[field]) for c in rows}
            values[field + "_masked"] = {
                norm(c[field].replace(c["family"], "SERVICE")) for c in rows
            }
        sets[split] = values
    return {
        f"{a}-{b}": {key: sorted(sets[a][key] & sets[b][key]) for key in sets[a]}
        for a, b in itertools.combinations(sets, 2)
    }


def verify(report, cases, db, ev, lookup):
    rows = report["rows"]
    require(
        [(r["repeat"], r["id"]) for r in rows]
        == [(i, c["id"]) for i in range(3) for c in cases],
        "case order",
    )
    ranks = []
    absent_hits = 0
    exact_targets = 0
    for i, r in enumerate(rows):
        c = cases[i % len(cases)]
        require(not r["error"] and r["category"] == c["category"], "invalid row")
        q = r["query"]
        if report["arm"] == "original":
            require(q == c["question"], "changed original")
        hits = [h["id"] for h in ev.candidates(db, q)]
        require(
            hits == r["hits"] and len(hits) <= 10 and len(set(hits)) == len(hits),
            "ranking",
        )
        require(q == rows[i % len(cases)]["query"], "unstable")
        if not c["reference"]:
            require(not set(r) & {"r1", "r3", "r5", "mrr10"}, "absent scored")
            absent_hits += bool(hits)
            continue
        pid = lookup[tuple(c["reference"])]
        rank = hits.index(pid) + 1 if pid in hits else 0
        ranks.append(rank)
        exact_targets += q == c["target"]
        for k in (1, 3, 5):
            require(r[f"r{k}"] == int(0 < rank <= k), "recall")
        require(r["mrr10"] == (1 / rank if rank else 0), "MRR")
    times = sorted(r["ms"] for r in rows)
    stats = {
        "queries": len(rows),
        "errors": 0,
        "empty": sum(not r["hits"] for r in rows),
        "p50_ms": median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "mrr10": mean(1 / r if r else 0 for r in ranks),
    }
    stats.update({f"r{k}": mean(0 < r <= k for r in ranks) for k in (1, 3, 5)})
    require(stats == report["overall"], "summary")
    return {
        "answerable": len(ranks) // 3,
        "absent": (len(rows) - len(ranks)) // 3,
        "absent_hits": absent_hits // 3,
        "exact_positive_targets": exact_targets // 3,
        "hits_at_3": sum(0 < r <= 3 for r in ranks) // 3,
        "mrr10": stats["mrr10"],
    }


def audit(replay):
    files, cases = dataset.generate()
    out = {"overlap": overlap(cases), "scores": {}}
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        ev = lab.assistant(tmp)
        db, _, _ = dataset.prepare(tmp, ev.index)
        with closing(sqlite3.connect(db)) as conn:
            lookup = {}
            for path, start, end, pid, body in conn.execute(
                "SELECT path,start,end,id,body FROM passages"
            ):
                digest = hashlib.sha256(files[path].encode()).hexdigest()
                require(
                    body == "".join(files[path].splitlines(True)[start - 1 : end]),
                    "span",
                )
                lookup[path, digest, start, end] = pid
        for split in ("validation", "held"):
            subset = [c for c in cases if c["split"] == split]
            for arm in ("original", "prompt", "adapted"):
                name = f"{split}-{arm}"
                report = json.loads(Path(f"results/{name}.json").read_text())
                require((report["split"], report["arm"]) == (split, arm), "metadata")
                out["scores"][name] = verify(report, subset, db, ev, lookup)
                if replay and arm == "adapted":
                    fresh = json.loads(Path(f".local/audit/{split}.json").read_text())
                    verify(fresh, subset, db, ev, lookup)

                    def stable(data):
                        return [
                            {k: v for k, v in row.items() if k != "ms"}
                            for row in data["rows"]
                        ]

                    require(stable(fresh) == stable(report), "replay mismatch")
                    out[split + "_replay"] = {
                        "matching_rows": len(fresh["rows"]),
                        "overall": fresh["overall"],
                    }
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(audit("--replay" in sys.argv), indent=2))
