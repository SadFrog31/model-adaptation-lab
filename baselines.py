"""Post-hoc v2 controls. Preserve the pinned index and original model logs."""

import json
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import lab
import robustness


def identifier(question):
    match = re.search(r"\b[a-z]+(?:_[a-z]+)+\b", question)
    return match[0] if match else question


def broad(conn, question, stop):
    words = [w for w in re.findall(r"\w+", question) if w.casefold() not in stop]
    if not words:
        return []
    expression = " OR ".join(f'"{w}"' for w in words)
    return [
        r[0]
        for r in conn.execute(
            """SELECT id FROM passages WHERE passages MATCH ?
        ORDER BY bm25(passages),path,start,id LIMIT 10""",
            (expression,),
        )
    ]


def compare(tmp):
    ev = lab.assistant(tmp)
    from local_knowledge_assistant.answer import STOP

    db, cases, _ = robustness.prepare(tmp, ev)
    output = {}
    with closing(sqlite3.connect(db)) as conn:
        for method in ("original", "identifier", "or"):
            hits = {"direct": [], "paraphrase": [], "code": [], "unsupported": []}
            for c in cases:
                kind = c["category"]
                if kind == "ambiguous":
                    continue
                q = c["question"]
                if method == "or":
                    ranked = broad(conn, q, STOP)
                else:
                    query = identifier(q) if method == "identifier" else q
                    ranked = [r["id"] for r in ev.candidates(db, query)]
                if kind == "absent":
                    if ranked:
                        hits["unsupported"].append(c["id"])
                elif ev.score(c["groups"], ranked)["r3"]:
                    hits[kind].append(c["id"])
            counts = {k: len(v) for k, v in hits.items()}
            counts["clear"] = sum(counts[k] for k in ("direct", "paraphrase", "code"))
            output[method] = {"counts": counts, "ids": hits}
    return output


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(json.dumps(compare(Path(work)), indent=2))
