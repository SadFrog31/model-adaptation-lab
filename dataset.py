"""Original synthetic service manuals and queries. No external records."""

import hashlib
import re
import sqlite3
from contextlib import closing

SPLITS = {
    "train": [
        "billing",
        "catalog",
        "mirror",
        "checkout",
        "ledger",
        "storage",
        "scanner",
        "registry",
        "metrics",
        "scheduler",
        "queue",
        "uploader",
        "archive",
        "cache",
        "monitor",
        "router",
        "backup",
        "journal",
        "worker",
        "search",
        "importer",
        "exporter",
        "reporting",
        "payroll",
        "parser",
        "renderer",
        "thumbnail",
        "warehouse",
        "cleaner",
        "messaging",
    ],
    "validation": [
        "assets",
        "inventory",
        "audit",
        "dispatcher",
        "formatter",
        "translator",
        "analytics",
        "logging",
        "feed",
        "decoder",
    ],
    "held": [
        "orders",
        "payments",
        "shipping",
        "accounts",
        "sessions",
        "notifications",
        "gateway",
        "downloads",
        "mailbox",
        "crawler",
        "indexer",
        "encoder",
        "compiler",
        "calendar",
        "sync",
        "photos",
        "comments",
        "profiles",
        "alerts",
        "invoices",
    ],
}
# Heading, colloquial request, documented setting unit
SETTINGS = [
    ("retention", "keep old data", "days"),
    ("timeout", "wait before giving up", "seconds"),
    ("capacity", "fit at once", "items"),
    ("concurrency", "run in parallel", "jobs"),
    ("retries", "try again after failure", "attempts"),
]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def generate():
    files = {}
    cases = []
    for split, names in SPLITS.items():
        for i, name in enumerate(names):
            key, phrase, unit = SETTINGS[i % len(SETTINGS)]
            func = f"validate_{name}"
            sections = [
                f"# {name} endpoint\nUse /api/{name}/v2.\n",
                f"# {name} {key}\nLimit is {i + 2} {unit}.\n",
                f"# Standard {name} quota\nAllow {100 + i} requests.\n",
                f"# Premium {name} quota\nAllow {500 + i} requests.\n",
                f"# {name} owner\nContact team {i + 4}.\n",
            ]
            files[name + ".md"] = "".join(sections)
            files[name + ".py"] = (
                f"def {func}(value):\n    return value is not None\n\ndef reset_{name}():\n    return False\n"
            )
            variant = "premium" if i % 2 else "standard"
            quantity = [
                "How long does",
                "How long does",
                "How many items can",
                "How many jobs can",
                "How often does",
            ][i % 5]
            examples = [
                ("exact", f"What is the {name} endpoint?", f"{name} endpoint", 1),
                ("semantic", f"{quantity} {name} {phrase}?", f"{name} {key}", 3),
                (
                    "python",
                    [
                        f"How does {func} work?",
                        f"Show the implementation of {func} please",
                    ][i % 2],
                    func,
                    1,
                ),
                (
                    "similar",
                    f"What is the {variant} {name} quota?",
                    f"{variant} {name} quota",
                    5 + 2 * (i % 2),
                ),
                (
                    "absent",
                    f"Does {name} support biometric authentication?",
                    f"{name} biometric authentication",
                    0,
                ),
            ]
            for category, q, target, start in examples:
                path = name + (".py" if category == "python" else ".md")
                ref = (
                    [
                        path,
                        digest(files[path].encode()),
                        start,
                        start + (2 if category == "python" else 1),
                    ]
                    if start
                    else None
                )
                cases.append(
                    {
                        "id": f"{name}-{category}",
                        "family": name,
                        "split": split,
                        "category": category,
                        "question": q,
                        "reference": ref,
                        "target": target,
                    }
                )
    validate(cases)
    return files, cases


def validate(cases):
    owners = {}
    seen = set()
    for c in cases:
        if owners.setdefault(c["family"], c["split"]) != c["split"]:
            raise ValueError("Family leak")
        for field in ("id", "question", "target"):
            key = (field, tuple(re.findall(r"\w+", c[field].casefold())))
            if not key[1] or key in seen:
                raise ValueError("Empty or duplicate " + field)
            seen.add(key)


def prepare(tmp, index):
    files, cases = generate()
    root = tmp / "sources"
    root.mkdir()
    for path, body in files.items():
        (root / path).write_text(body)
    db = tmp / "index.sqlite"
    index(root, db)
    with closing(sqlite3.connect(db)) as conn:
        mapping = {
            (path, d, start, end): pid
            for path, d, start, end, pid in conn.execute(
                "SELECT path,digest,start,end,id FROM passages JOIN files USING(path)"
            )
        }
    for c in cases:
        ref = c["reference"]
        c["groups"] = [[mapping[tuple(ref)]]] if ref else []
    return db, cases, set(mapping.values())
