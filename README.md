# Model Adaptation Lab

**Pause integration.** A local Qwen2.5 0.5B LoRA model found 80/80
passages in the original experiment. It reproduced that result, then missed
all 12 unfamiliar paraphrases on a separately frozen challenge.

| Robustness v2 | Clear hits @3 | Both interpretations @3 | Unsupported queries with hits ↓ | p95 |
| --- | ---: | ---: | ---: | ---: |
| Original search | 14/32 | 6/12 | 0/16 | 0.49 ms |
| Prompted rewrite | 13/32 | 7/12 | 5/16 | 314 ms |
| Adapted rewrite | 17/32 | 6/12 | 3/16 | 303 ms |

The adapter's three gains over original search came from preserving Python
identifiers. The same behavior turned “Who maintains split_skein?” into
a lookup for the function, even though its source gives no maintainer.
Keep the assistant unchanged.

[Robustness results](v2/README.md) · [Frozen decision rules](v2/protocol.md) ·
[Reproduce v2](v2/reproduce.md) · [Audit of 3ab9923](audit/README.md)

## Original experiment (v1)

The first experiment cleared its [integration screening criteria](results/decision.json).
The audit reproduced every adapted rewrite and ranking. All 11 question
patterns and 10 target patterns crossed splits after masking service names.
The v2 decision above supersedes the original recommendation.

[Reproduce or audit](docs/reproduce.md) · [Experiment design](docs/protocol.md) ·
[Hardware and licensing](docs/feasibility.md) · [Run record](docs/status.md)

## What changed in search?

For “How long does payments wait before giving up?” the original search
requires every remaining word to match. The prompted model produced
`payment timeout`. The manual uses the plural `payments`, so that also
returned nothing. The adapted model emitted `payments timeout` and found
the section at rank one.

Rewriting can also break a working query. The prompt changed “What is
the standard alerts quota?” into `alerts limit`, retrieving the concurrency
section. Original search and the adapted rewrite both found the quota.

## V1 held-out results

80 answerable questions and 20 absent questions across 20 service families.
Each link opens the complete query log. RSS and CUDA are separate peak
measurements in MiB. Timings include rewriting and retrieval.

| Method | Found @3 | MRR@10 | p50 / p95 ms | RSS / CUDA |
| --- | ---: | ---: | ---: | ---: |
| [Original](results/held-original.json) | 50/80 (62.5%) | .625 | 0.35 / 0.44 | 22 / 0 |
| [Prompted](results/held-prompt.json) | 54/80 (67.5%) | .675 | 153.51 / 255.05 | 1,762 / 965 |
| [Merged LoRA](results/held-adapted.json) | 80/80 (100%) | 1.000 | 152.95 / 254.26 | 1,802 / 965 |

| Top-three hits out of 20 | Exact | Paraphrase | Python | Similar sections |
| --- | ---: | ---: | ---: | ---: |
| Original | 20 | 0 | 10 | 20 |
| Prompted | 18 | 4 | 19 | 13 |
| Merged LoRA | 20 | 20 | 20 | 20 |

Every success ranked first. Recall@1, @3 and @5 agreed. Against prompting,
adaptation won 26, tied 54 and lost zero. All three methods returned empty
results on all 20 absent questions. They share one biometric-authentication
template, so this gives weak evidence about abstention. Three warm passes
agreed on ranks and rewrites with zero execution errors. Small latency
differences between model runs fall within the observed variation.

## How the experiment works

- [Read pinned assistant code](lab.py) into temporary storage. Index 120
  synthetic files with its actual chunker, then use its ask tokenizer,
  SQLite FTS5 AND search, BM25 ranking and evaluation functions.
- [Generate 300 cases](dataset.py) with separate service families for training,
  validation and final testing. Original and prompted validation found
  25 and 29 of 40. Reference keywords recovered all 11 prompt misses.
- [Train once](train.py) on 150 pairs after verifying export compatibility.
  LoRA updated 540,672 parameters on one RTX 3060. The [training log](results/training.json)
  records 90 updates. The export missed one validation case, rewriting
  the service name `feed` as `run` in `run concurrency`.
- Reload the merged BF16 safetensors in local Transformers for measurement.
  No low-bit quantization, remote inference or paid API usage. Weights stay
  local. This standalone lab evaluates lexical retrieval only. It makes no
  claims about embeddings, Ollama compatibility or final answer accuracy.

With the assistant cloned next to this repository, audit the saved runs
without downloading model weights using Python 3.12 and SQLite FTS5.

```bash
sha256sum -c freeze.sha256
python3 -m unittest -v
python3 gate.py
```
