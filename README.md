# Model Adaptation Lab

Test whether a LoRA query rewriter helps a local search engine find relevant passages for unfamiliar questions.

![Top-three hits on 32 clear requests were 14 for original search, 13 for prompted rewriting and 17 for LoRA. LoRA missed all 12 new paraphrases.](docs/media/overview.svg)

## Quick start

Replay the saved decisions with Python 3.12, SQLite FTS5 and Git on Linux or WSL. No GPU or model download is required. Run from the lab root with the assistant repository beside it.

```bash
repo=https://github.com/SadFrog31/local-knowledge-assistant.git
test -d ../local-knowledge-assistant ||
  git clone "$repo" ../local-knowledge-assistant
python3 decision.py
```

The first field should read `"recommendation": "do not integrate"`. See [reproduction details](docs/reproduce.md) for the pinned assistant revision.

## Results

**Keep the original search.** The [v2 evaluation](v2/README.md) found three extra top-three hits with LoRA, all for Python identifiers. The rewriter missed **12/12 unfamiliar paraphrases** and returned passages for **3/16 unsupported questions** that originally had no match.

**A simple rule found more.** In [post-hoc controls](v2/README.md#post-hoc-controls), extracting a Python identifier reached 20/32 clear hits versus 17/32 for LoRA. Broad keyword matching reached 30/32 but also retrieved passages for all 16 unsupported questions.

For example, the model shortened “Who maintains split_skein?” to [the function name](v2/adapted.json#L748-L756). The definition matched, but it never named a maintainer.

## Limits

The [earlier 80/80 result](docs/comparison.md#original-v1-measured-transfer-across-overlapping-templates) came from overlapping templates. Both the corpus and wording changed in v2. The training questions use a small set of templates. The extra controls reuse v2 cases and need independent confirmation. The [separate embedding study](docs/comparison.md#original-v1-measured-transfer-across-overlapping-templates) compared 52/80 for strict AND with 80/80 for embeddings on different data. Neither study measured answer correctness.

## Design decisions

- **Hold search constant.** Original, prompted and fine-tuned queries use the same pinned SQLite FTS5 index and BM25 ranking. [Compare the methods](docs/comparison.md).
- **Measure failure modes separately.** The [protocol](v2/protocol.md) distinguishes clear, ambiguous and unsupported questions. More hits can expose misleading evidence.
- **Replay before integrating.** The [decision script](decision.py) rebuilds metrics from saved observations and checks frozen inputs. [Training and hardware notes](docs/feasibility.md).
