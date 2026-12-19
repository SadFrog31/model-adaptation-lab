"""Supplementary paired statistics for the robustness v2 comparisons.

Reads the published v2/decision.json and v2/posthoc.json, which CI verifies
(frozen.py is diffed against the decision; test_baselines replays the
controls). Reports Wilson 95% intervals per arm and exact two-sided sign
tests and Newcombe paired difference intervals on top-three changes. This never changes the decision: the
preregistered gate in v2/protocol.md uses counts, not p-values. Identifier
and OR rows are post-hoc controls chosen after seeing the model results.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "v2"


def case_ids():
    """Request ids built from the frozen case files, as robustness.py names them."""
    clear, unsupported = set(), set()
    for name, *_ in json.loads((ROOT / "cases.json").read_text()):
        clear |= {f"{name}-direct", f"{name}-paraphrase"}
        unsupported.add(f"{name}-absent")
    for name, _, _, *missing in json.loads((ROOT / "code.json").read_text()):
        clear.add(f"{name}-code")
        if missing:
            unsupported.add(f"{name}-absent")
    return clear, unsupported


CLEAR_IDS, UNSUPPORTED_IDS = case_ids()
# Denominators fixed by v2/protocol.md: 32 clear and 16 unsupported requests.
CLEAR, UNSUPPORTED = len(CLEAR_IDS), len(UNSUPPORTED_IDS)
assert (CLEAR, UNSUPPORTED) == (32, 16), "v2 case files no longer match the protocol"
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


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values, capped at 1, in input order."""
    m = len(pvalues)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=pvalues.__getitem__)):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def wilson_limits(k, n):
    centre = (k + Z * Z / 2) / (n + Z * Z)
    half = Z * math.sqrt(k * (n - k) / n + Z * Z / 4) / (n + Z * Z)
    return max(0.0, centre - half), min(1.0, centre + half)


def wilson(k, n):
    return [round(limit, 3) for limit in wilson_limits(k, n)]


def paired_interval(both, wins, losses, n):
    """Newcombe (1998, method 10) 95% interval for a paired difference in hits.

    both, wins and losses count requests where both arms hit, only the first
    arm hit, and only the second arm hit. n is the number of requests.
    """
    p1, p2 = (both + wins) / n, (both + losses) / n
    l1, u1 = wilson_limits(both + wins, n)
    l2, u2 = wilson_limits(both + losses, n)
    neither = n - both - wins - losses
    margins = (both + wins) * (losses + neither) * (both + losses) * (wins + neither)
    phi = 0.0
    if margins:
        phi = max(0.0, (both * neither - wins * losses) / math.sqrt(margins))
    d = p1 - p2
    low = d - math.sqrt(
        (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)
    )
    high = d + math.sqrt(
        (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)
    )
    return [round(max(-1.0, low), 3), round(min(1.0, high), 3)]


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
        if not sets["clear"] <= CLEAR_IDS or not sets["exposure"] <= UNSUPPORTED_IDS:
            raise ValueError(f"{arm}: ids outside the frozen v2 request set")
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
    pairs, raw_p = [], []
    for a, b in PAIRS:
        wins = sorted(data[a]["clear"] - data[b]["clear"])
        losses = sorted(data[b]["clear"] - data[a]["clear"])
        both = len(data[a]["clear"] & data[b]["clear"])
        raw_p.append(sign_test(len(wins), len(losses)))
        pairs.append(
            {
                "arm": a,
                "versus": b,
                "wins": wins,
                "losses": losses,
                # Three significant figures: small p-values must not round to zero.
                "sign_test_p": float(f"{raw_p[-1]:.3g}"),
                # Smallest p this many changed requests could ever give (power limit).
                "min_possible_p": float(
                    f"{sign_test(len(wins) + len(losses), 0):.3g}"
                ),
                "difference": round((len(wins) - len(losses)) / CLEAR, 3),
                "difference_interval": paired_interval(
                    both, len(wins), len(losses), CLEAR
                ),
                "new_exposure": sorted(data[a]["exposure"] - data[b]["exposure"]),
                "post_hoc": a in POSTHOC_ARMS or b in POSTHOC_ARMS,
            }
        )
    for pair, holm in zip(pairs, holm_adjust(raw_p)):
        pair["holm_p"] = float(f"{holm:.3g}")
    return {
        "note": "Supplementary only. The preregistered decision is unchanged.",
        "caveats": [
            (
                f"{len(PAIRS)} sign tests. holm_p is Holm-adjusted over the family "
                "of all pairs, post hoc pairs included; sign_test_p stays "
                "uncorrected."
            ),
            "No alpha was preregistered; the gate uses counts, not p-values.",
            (
                f"Only {CLEAR} clear and {UNSUPPORTED} unsupported requests: low "
                "power. min_possible_p is the smallest p the observed number of "
                "changed requests could give."
            ),
            (
                "difference_interval is Newcombe's paired 95% interval for the "
                "change in clear hits at rank 3."
            ),
        ],
        "recommendation": "do not integrate" if not decision["advance"] else "advance",
        "family_size": len(PAIRS),
        "arms": per_arm,
        "pairs": pairs,
    }


def main():
    decision = json.loads((ROOT / "decision.json").read_text())
    posthoc = json.loads((ROOT / "posthoc.json").read_text())
    print(json.dumps(report(decision, posthoc), indent=2))


if __name__ == "__main__":
    main()
