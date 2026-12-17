# Model Adaptation Lab

Should you fine-tune a model to improve search? This lab tested a LoRA query rewriter against simpler options and recommends not integrating it, with the evidence for why.

![Top-three hits on 32 clear requests were 14 for original search, 13 for prompted rewriting and 17 for LoRA. LoRA missed all 12 new paraphrases.](docs/media/overview.svg)

## Key results

- **Recommended not shipping the fine-tuned model.** LoRA found 3 more top-three hits than original search (17 vs 14 of 32), all for Python identifiers and within chance (sign test p = 0.25). It missed 12 of 12 unfamiliar paraphrases and returned passages for 3 of 16 questions the documents can't answer.
- **A simple rule did at least as well without a model.** In post-hoc controls, extracting a Python identifier from the question reached 20 of 32 top-three hits, against 17 for LoRA, with no model call (not a significant difference). It shares LoRA's weakness: it returned passages for 4 of 16 unanswerable questions (LoRA: 3).
- **Caught my own inflated result.** An earlier 80/80 score came from test questions that shared templates with the training data. An audit found the overlap, and the v2 study used a new corpus and new wording.

**Tech:** Python 3.12 · PyTorch · Transformers · PEFT (LoRA) · SQLite FTS5 · GitHub Actions (CPU replay)

## Quick start

Replay the saved decisions with Python 3.12, SQLite FTS5 and Git on Linux or WSL. No GPU or model download is required. Run from the lab root with the assistant repository beside it.

```bash
repo=https://github.com/SadFrog31/local-knowledge-assistant.git
test -d ../local-knowledge-assistant ||
  git clone "$repo" ../local-knowledge-assistant
python3 decision.py
```

The first field should read `"recommendation": "do not integrate"`. See [reproduction details](docs/reproduce.md) for the pinned assistant revision.

## Results in detail

**Keep the original search.** The [v2 evaluation](v2/README.md) found three extra top-three hits with LoRA, all for Python identifiers. The rewriter missed **12/12 unfamiliar paraphrases** and returned passages for **3/16 unsupported questions** that originally had no match.

**A simple rule found more.** In [post-hoc controls](v2/README.md#post-hoc-controls), extracting a Python identifier reached 20/32 clear hits versus 17/32 for LoRA. Broad keyword matching reached 30/32 but also retrieved passages for all 16 unsupported questions. LoRA's three extra hits over original search are within chance (sign test p = 0.25); see [how much is noise](v2/README.md#how-much-is-noise).

For example, the model shortened “Who maintains split_skein?” to [the function name](v2/adapted.json#L748-L756). The definition matched, but it never named a maintainer.

## Limits

The [earlier 80/80 result](docs/comparison.md#original-v1-measured-transfer-across-overlapping-templates) came from overlapping templates. Both the corpus and wording changed in v2. The training questions use a small set of templates. The extra controls reuse v2 cases and need independent confirmation. The [separate embedding study](docs/comparison.md#original-v1-measured-transfer-across-overlapping-templates) compared 52/80 for strict AND with 80/80 for embeddings on different data. Neither study measured answer correctness.

## Next steps for production

- **Scaling:** if adaptation is revisited, train on real user queries instead of templates, and gate integration on the same frozen robustness and unsupported-question checks.
- **Monitoring:** log every query rewrite and track hits on questions the documents can't answer, so a rewriter can't quietly turn correct declines into wrong answers.
- **Cost:** the identifier rule adds no model call per query. Any rewriter must beat it, without more hits on unanswerable questions, by enough to pay for a model call on every search.

## Repository map

The checksum manifests freeze most experiment code, so files stay at the
root. Edit frozen files only with a new preregistration.

| Role | Files |
|---|---|
| Frozen v1 experiment ([freeze.sha256](freeze.sha256)) | `dataset.py`, `lab.py`, `model.py`, `train.py`, `gate.py`, `docs/protocol.md`, `model.rev`, `model.sha256`, archived lock in `historical/` |
| Frozen v2 study ([v2/freeze.sha256](v2/freeze.sha256)) | `robustness.py`, `audit_v1.py`, `v2/cases.json`, `v2/code.json`, `v2/protocol.md`, `results/export.sha256` |
| Saved observations | `results/`, `v2/*.json`, `audit/` |
| Current review | `decision.py` (gate), `frozen.py` (v2 replay), `stats.py` (supplementary intervals and sign tests) |
| Post-hoc controls | `baselines.py` → `v2/posthoc.json` |
| Optional GPU check | `check_loading.py` |
| Tests | `test_*.py` (`python3 -m unittest`) |

`docs/status.md` is the historical v1 milestone record. The current result is [v2](v2/README.md).

## Design decisions

- **Hold search constant.** Original, prompted and fine-tuned queries use the same pinned SQLite FTS5 index and BM25 ranking. [Compare the methods](docs/comparison.md).
- **Measure failure modes separately.** The [protocol](v2/protocol.md) distinguishes clear, ambiguous and unsupported questions. More hits can expose misleading evidence.
- **Replay before integrating.** The [decision script](decision.py) rebuilds metrics from saved observations and checks frozen inputs. [Training and hardware notes](docs/feasibility.md).
