# Reproduce the decision from saved observations

Run from the lab root on Linux or WSL with Git, GNU sha256sum and
Python 3.12 with SQLite FTS5. If the sibling already contains the
[required commit](https://github.com/SadFrog31/local-knowledge-assistant/tree/181b32ad5f1bed7b89449f59c004b058e6a54d61),
skip the clone. The lab reads pinned source blobs with git show and
builds indexes in temporary directories. No branch switch is needed.

```bash
git clone https://github.com/SadFrog31/local-knowledge-assistant.git ../local-knowledge-assistant
python3 decision.py
python3 -m unittest -v
```

Expect `recommendation` to be `do not integrate`, with
[`robustness_v2.advance` false](../v2/decision.json) and
[`historical_v1.advance` true](../results/decision.json). Successful
execution means the records were processed. A failed integration criterion
is a valid outcome. Missing or inconsistent observations raise an error.

## What the gate verifies

- [decision.py](../decision.py) verifies both checksum manifests. It checks
  case order, repeat stability, execution errors and positive finite timings.
  It never loads a model or reads either published decision to decide.
- **Historical v1** uses the frozen reader for row alignment only. The
  review gate reconstructs relevance from the indexed reference spans,
  checks each stable ranking against its saved query, and recalculates
  recall, reciprocal rank, paired changes and unsupported retrieval.
  It pools recorded times across repeats for nearest-rank p95. The CUDA
  peak is a process observation in the [adapted log](../results/held-adapted.json),
  so it cannot be derived from query rows.
- **Robustness v2** uses the [frozen scorer](../robustness.py). It replays
  each saved query, rejects inconsistent ranks or per-case metrics and
  aggregates verified rows under the [v2 rules](../v2/protocol.md).
  Only this decision controls the recommendation.
- The [historical gate](../gate.py) is part of the [v1 freeze](../freeze.sha256).
  Its standalone command trusts stored summaries. Use `decision.py` for
  review. [Tests](../test_decision.py) alter summaries, scores, timings and
  misses in memory and compare the unmodified decisions to both publications.

## Check the supporting evidence

```bash
sha256sum -c v2/freeze.sha256
python3 audit_v1.py
python3 frozen.py | diff - v2/decision.json
python3 stats.py   # supplementary intervals and sign tests
```

The audit checks template overlap, all saved v1 validation and held rows
and agreement with their summaries. The diff should be empty. Neither
command measures fresh latency or regenerates rewrites. The recorded
[GPU replay](../audit/report.json) also checked fresh v1 inference.
For the separate procedures see [v1 replay](../audit/README.md) and
[v2 replay](../v2/reproduce.md). Both require the original local export.

## Historical model setup

The root project now installs maintained dependencies. The original project and
lock are archived in `historical/`. Both `decision.py` and `frozen.py` check the
unchanged manifests in a temporary tree with that lock. Direct root checks of
`freeze.sha256` and the frozen `robustness.py` CLI expect the old lock. For
historical commands use a separate checkout at `eac9a27`.


Use the [maintenance checks](maintenance.md) for all new verification.
The following setup is only for the optional model replay procedures.
Use a separate clone with uv, a compatible NVIDIA driver and BF16 hardware.
Git stores hashes only. Downloading the base does not restore the adapter.
See the [original experiment instructions](https://github.com/SadFrog31/model-adaptation-lab/blob/3ab9923/docs/reproduce.md)
for training provenance. Those historical commands overwrite result files.
Both public datasets are spent for future model selection.

## Download once

```bash
set -eu
uv sync --locked --python 3.12
.venv/bin/ruff check .
mkdir -p .local/base
rev=$(cat model.rev)
while read -r hash path; do
  curl -fsSL --retry 3 "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$rev/${path##*/}" -o "$path"
done < model.sha256
sha256sum -c model.sha256
```

## Review status after numeric validation

The maintained decision.py checks positive finite timings, integer repeat indices, finite v2 score fields and positive finite historical peak allocation. JSON booleans are invalid for these measurements. The original frozen scripts remain historical artifacts. Use `python3 decision.py` for current validation. Rechecking saved observations retained both decisions, including the v2 recommendation to keep the rewriter out of integration. No inference or training was repeated.

## Evaluation integrity

The datasets, scoring code and thresholds are frozen; `freeze.sha256` and `v2/freeze.sha256` pin them, and CI diffs the replayed decision against the recorded `v2/decision.json`. `stats.py` output is supplementary analysis added afterwards; it marks arms and comparisons that involve post-hoc control arms as `post_hoc`. P-values and intervals are supplementary and never gate a decision; `holm_p` is the Holm-adjusted p over all 6 pairs and `sign_test_p` stays uncorrected. Replay (`frozen.py`, `decision.py`) recomputes decisions from saved observations on CPU and does not repeat inference. Fresh inference needs the model and GPU steps above and would be a new experiment.
