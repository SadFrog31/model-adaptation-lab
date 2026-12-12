"""Run each arm in a separate process, with identical temporary indexes."""

import argparse
import importlib
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from dataset import prepare

PIN = "181b32ad5f1bed7b89449f59c004b058e6a54d61"


def assistant(tmp):
    # Extract only pinned Python blobs. Never import from the working tree.
    package = "local_knowledge_assistant"
    dest = tmp / package
    dest.mkdir()
    for module in [
        "__init__",
        "answer",
        "retrieval",
        "index",
        "evaluation",
        "embeddings",
        "ollama",
        "discovery",
        "chunking",
    ]:
        name = module + ".py"
        blob = subprocess.check_output(
            [
                "git",
                "-C",
                "../local-knowledge-assistant",
                "show",
                f"{PIN}:src/{package}/{name}",
            ]
        )
        (dest / name).write_bytes(blob)
    sys.path.insert(0, str(tmp))
    return importlib.import_module(package + ".evaluation")


def measure(cases, db, known, ev, transform):
    rows = []
    for repeat in range(3):
        for c in cases:
            error = None
            query = None
            start = perf_counter()
            try:
                query = transform(c["question"])
                if not query:
                    raise ValueError("Empty rewrite")
                hits = [h["id"] for h in ev.candidates(db, query)]
            except (ValueError, RuntimeError) as exc:
                hits = []
                error = str(exc)
            ms = round(1000 * (perf_counter() - start), 4)
            if set(hits) - known or len(set(hits)) != len(hits):
                raise ValueError("Invalid hit")
            rows.append(
                dict(
                    id=c["id"],
                    category=c["category"],
                    repeat=repeat,
                    query=query,
                    hits=hits,
                    error=error,
                    ms=ms,
                    **ev.score(c["groups"], hits),
                )
            )
    return {
        "overall": ev.summarize(rows),
        "runs": [ev.summarize([r for r in rows if r["repeat"] == i]) for i in range(3)],
        "categories": {
            k: ev.summarize([r for r in rows if r["category"] == k])
            for k in sorted({c["category"] for c in cases})
        },
        "rows": rows,
    }


def run(split, arm):
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        ev = assistant(tmp)
        db, cases, known = prepare(tmp, ev.index)
        subset = [c for c in cases if c["split"] == split]
        transform = str
        if arm != "original":
            import model

            net, tok = model.load(
                model.BASE if arm == "prompt" else Path(".local/merged")
            )

            def transform(q):
                return model.rewrite(net, tok, q)

        ev.candidates(db, transform("How does clear_buffer work?"))
        report = measure(subset, db, known, ev, transform)
        report.update(
            split=split,
            arm=arm,
            passages=len(known),
            rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            cuda_allocated_mib=model.torch.cuda.max_memory_allocated() / 2**20
            if arm != "original"
            else 0,
        )
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["validation", "held"])
    cli.add_argument("arm", choices=["original", "prompt", "adapted"])
    args = cli.parse_args()
    report = run(args.split, args.arm)
    print(report["overall"])
    Path(f"results/{args.split}-{args.arm}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
