"""Supplementary paired statistics for the robustness v2 comparisons.

Reads the published v2/decision.json and v2/posthoc.json, which CI verifies
(frozen.py is diffed against the decision; test_baselines replays the
controls). Reports Wilson 95% intervals per arm and exact two-sided sign
tests on paired top-three changes. This never changes the decision: the
preregistered gate in v2/protocol.md uses counts, not p-values. Identifier
and OR rows are post-hoc controls chosen after seeing the model results.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "v2"
# Denominators fixed by v2/protocol.md: 32 clear and 16 unsupported requests.
CLEAR, UNSUPPORTED = 32, 16
Z = 1.959963984540054
FROZEN_ARMS = ("original", "prompt", "adapted")
POSTHOC_ARMS = ("identifier", "or")
PAIRS = (
    ("adapted", "original"),
    ("adapted", "prompt"),
    ("prompt", "original"),
    ("identifier", "original"),
    ("identifier", "adapted"),
    ("or", "original"),
)


def sign_test(wins, losses):
    """Exact two-sided binomial test of wins vs losses, ties excluded."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def wilson(k, n):
    centre = (k + Z * Z / 2) / (n + Z * Z)
    half = Z * math.sqrt(k * (n - k) / n + Z * Z / 4) / (n + Z * Z)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def arms(decision, posthoc):
    result = {}
    for arm in FROZEN_ARMS:
        stats = decision["stats"][arm]
        result[arm] = {"clear": set(stats["hits"]), "exposure": set(stats["exposure"])}
    for arm in POSTHOC_ARMS:
        ids = posthoc[arm]["ids"]
        clear = set(ids["direct"]) | set(ids["paraphrase"]) | set(ids["code"])
        result[arm] = {"clear": clear, "exposure": set(ids["unsupported"])}
    original = posthoc["original"]["ids"]
    recomputed = (
        set(original["direct"]) | set(original["paraphrase"]) | set(original["code"])
    )
    if recomputed != result["original"]["clear"]:
        raise ValueError("decision.json and posthoc.json disagree on original search")
    for arm, sets in result.items():
        if len(sets["clear"]) > CLEAR or len(sets["exposure"]) > UNSUPPORTED:
            raise ValueError(f"{arm}: more hits than requests")
    return result


def report(decision, posthoc):
    data = arms(decision, posthoc)
    per_arm = {
        arm: {
            "clear_hits_at_3": [len(sets["clear"]), CLEAR],
            "clear_interval": wilson(len(sets["clear"]), CLEAR),
            "unsupported_exposed": [len(sets["exposure"]), UNSUPPORTED],
            "exposure_interval": wilson(len(sets["exposure"]), UNSUPPORTED),
            "post_hoc": arm in POSTHOC_ARMS,
        }
        for arm, sets in data.items()
    }
    pairs = []
    for a, b in PAIRS:
        wins = sorted(data[a]["clear"] - data[b]["clear"])
        losses = sorted(data[b]["clear"] - data[a]["clear"])
        pairs.append(
            {
                "arm": a,
                "versus": b,
                "wins": wins,
                "losses": losses,
                # Three significant figures: small p-values must not round to zero.
                "sign_test_p": float(f"{sign_test(len(wins), len(losses)):.3g}"),
                "new_exposure": sorted(data[a]["exposure"] - data[b]["exposure"]),
                "post_hoc": a in POSTHOC_ARMS or b in POSTHOC_ARMS,
            }
        )
    return {
        "note": "Supplementary only. The preregistered decision is unchanged.",
        "recommendation": "do not integrate" if not decision["advance"] else "advance",
        "arms": per_arm,
        "pairs": pairs,
    }


def main():
    decision = json.loads((ROOT / "decision.json").read_text())
    posthoc = json.loads((ROOT / "posthoc.json").read_text())
    print(json.dumps(report(decision, posthoc), indent=2))


if __name__ == "__main__":
    main()
