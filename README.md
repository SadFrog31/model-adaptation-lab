# Model Adaptation Lab

**Do not integrate the query rewriter into Local Knowledge Assistant.**
The adapted model [missed all 12 unfamiliar paraphrases](v2/decision.json#L95-L106).
Its [three gains over original search](v2/decision.json#L146-L154) came
entirely from Python identifiers. It also [returned passages for three
unsupported questions](v2/decision.json#L134-L144) that original search
left empty. Keep the existing retrieval path.

[Decision checks](v2/decision.json#L170-L187) · [Failure analysis](v2/README.md) ·
[Verify locally](#verify-the-decision) · [Original experiment audit](audit/README.md)

## Robustness v2 determines the decision

The lab compares the original question, a [fixed few-shot prompt](model.py)
and the same local Qwen2.5 0.5B model with a [merged LoRA adapter](results/export.sha256).
All use the [assistant's pinned SQLite FTS5 search and BM25 ranking](lab.py).
The [v2 cases and criteria](v2/protocol.md) were frozen before running the
unchanged models on new topics, wording and near-matches.

| Method and raw log | Clear hits @3 | Both interpretations @3 | Unsupported with hits ↓ | Warm p95 |
| --- | ---: | ---: | ---: | ---: |
| [Original](v2/original.json) | [14/32](v2/decision.json#L3-L45) | [6/12](v2/decision.json#L3-L45) | [0/16](v2/decision.json#L3-L45) | [0.49 ms](v2/decision.json#L3-L45) |
| [Prompted](v2/prompt.json) | [13/32](v2/decision.json#L46-L94) | [7/12](v2/decision.json#L46-L94) | [5/16](v2/decision.json#L46-L94) | [314 ms](v2/decision.json#L46-L94) |
| [Adapted](v2/adapted.json) | [17/32](v2/decision.json#L95-L145) | [6/12](v2/decision.json#L95-L145) | [3/16](v2/decision.json#L95-L145) | [303 ms](v2/decision.json#L95-L145) |

A clear hit means the labeled passage appeared in the first three results.
Ambiguous requests need both plausible passages there. For unsupported
questions, fewer results are better. Timings include rewriting and search.

**Why a hit can hurt.** [“Who maintains split_skein?”](v2/code.json#L8)
became [`split_skein`](v2/adapted.json#L748-L756). The function body
matched, but it contains no maintainer. A hit bypasses the assistant's
early no-result shortcut. The experiment measures retrieval only, so it
cannot tell us whether the answer model would still decline.

## Original v1 measured transfer across overlapping templates

| Historical method | Top-three hits on answerable questions |
| --- | ---: |
| Original | [50/80](results/held-original.json) |
| Prompted | [54/80](results/held-prompt.json) |
| Adapted | [80/80](results/held-adapted.json) |

Original used the pinned assistant’s strict AND search. This experiment
compared query rewriting strategies. It did not measure the gain over
an OR search. The assistant’s separate [52/80 versus 80/80 study](https://github.com/SadFrog31/local-knowledge-assistant/blob/181b32ad5f1bed7b89449f59c004b058e6a54d61/README.md)
compared strict AND with embeddings on different data. Neither comparison
establishes a general advantage over lexical search.

The [replay reproduced every held rewrite and ranking](audit/report.json#L179-L192).
Service names differed across splits, but masking them revealed
[11 shared question patterns and 10 shared rewrite patterns](audit/report.json#L40-L75).
The [v1 audit](audit/README.md) found no gold inputs in generation.
The [historical pass](results/decision.json) applies to familiar templates.
V2 changed the corpus and task mix as well as wording, so the two scores
cannot isolate the effect of any single change.

[V1 protocol](docs/protocol.md) · [Training record](results/training.json) ·
[Hardware and licensing](docs/feasibility.md) · [Export check](results/probe.json)

## Verify the decision

See [dependency maintenance](docs/maintenance.md) for the current lock,
security review and offline GPU loading check.

From this repository on Linux or WSL, use Python 3.12 with SQLite FTS5,
Git and the sibling checkout. No GPU, model downloads or training are needed.

```bash
# Skip this clone if the sibling is already present.
git clone https://github.com/SadFrog31/local-knowledge-assistant.git ../local-knowledge-assistant
python3 decision.py
python3 -m unittest -v
```

The [review gate](decision.py) verifies both freezes, checks saved rankings
against temporary indexes and rebuilds quality and latency from individual
observations. Its first output field is the recommendation. The original
`gate.py` remains frozen for provenance. [Reproduction details](docs/reproduce.md)
explain the difference and the [regression tests](test_decision.py).

## What would justify another integration review?

- Show a repeatable advantage over both baselines on independently authored
  queries and larger repositories. Hold out entire policy and phrasing
  families, check near-duplicates and report paired uncertainty by domain.
- Demonstrate that gains extend beyond identifier lookup while preserving
  qualifiers, covering ambiguous requests and avoiding unsupported evidence.
- Test answer correctness, citation support and abstention with the answer
  model running. Measure end-to-end tail latency and peak memory under
  realistic load. Freeze the acceptance criteria on fresh data first.

## CPU verification

With a sibling clone of `local-knowledge-assistant` containing commit
`181b32a`, run `python3.12 -S -m unittest` and `python3.12 -S frozen.py`.
The [CI workflow](.github/workflows/ci.yml) checks out that revision and
uses the archived lock for historical checks. It requires no weights,
training or GPU. The MIT license covers this repository’s original code.
See [upstream model terms](docs/feasibility.md) for external assets.
