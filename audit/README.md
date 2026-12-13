# Audit of 3ab9923

## Finding

The perfect held score reproduces on the frozen task. It measures service
name substitution across familiar policies. It does not establish that the
model handles new phrasing or policy families.

## Evidence

- [Pairwise audit](report.json) lowercases and extracts word tokens, keeping
  underscores. All split pairs have zero shared service names, normalized
  questions and normalized target strings. After replacing the service
  name even inside identifiers, all 11 question and 10 target patterns
  occur in every split. Every validation and held case therefore has a
  training near-duplicate differing only in service name. Both Python
  phrasings map to the same identifier pattern.
- All five semantic policies recur (retention, timeout, capacity,
  concurrency and retries). Endpoint, standard/premium quotas, validation
  functions and the missing biometric feature recur too. Values restart
  with the service index. The index includes all 420 passages across splits
  by design. Service isolation is genuine, linguistic isolation is absent.
- [Training](../train.py) filters to 150 training pairs before batching.
  Only training completions supply label tokens. Validation targets check
  headroom. All questions including held undergo a tokenizer equality check
  after export. Neither check supplies held supervision. [Inference](../lab.py)
  calls the transform on the question string alone. [The model](../model.py)
  sees a fixed five-example system message and this user string. No passage,
  answer, category, ID, reference or target enters generation. The original
  transform is identity. Candidates are retrieved before scoring. The
  adapted output equals the exact reference rewrite on 80/80 held positives,
  versus 42/80 for prompting. That is a diagnostic, never the relevance rule.
- The [independent checker](../audit_v1.py) rebuilds the pinned assistant
  index, checks literal passage spans, reruns the saved queries and compares
  IDs in order, then computes first matching one-based ranks, Recall@1/3/5
  and reciprocal rank through ten, zero on misses. All six reports agree.
  All successful matches ranked first. Held totals are 50, 54 and 80 of
  80. Validation totals are 25, 29 and 39 of 40. Summaries pool three
  equal passes, so 300 held timings represent 100 distinct questions.
  All 20 held and 10 validation negatives were empty per arm per pass.
  No-hit search triggers the assistant's early abstention. Nonempty search
  can still lead to a declined answer. No answer model ran.
- After verifying the original freeze, base and export hashes, a fresh GPU
  run of the existing merged export matched every non-timing row field
  across 300 held and 150 validation observations. Held p95 was 236.39 ms
  versus 254.26 ms previously. This reproduces inference, not retraining.
  The known tokenizer warning recurred. No tokenizer changes were made.

## Implementation versus dataset

No observed scoring or gold-input defect explains the result. A real
validation weakness is that v1 gate.read checks row order, errors and
stable outputs but trusts stored scores and summary metrics
for the decision. For example, changing only overall recall can change
a gate without changing any hit. The independent recalculation found no
such discrepancy. The [current review gate](../decision.py) derives the
historical decision from the recorded observations and uses v2 for the
integration recommendation. See [verification commands](../docs/reproduce.md).
The original runner also allows overwriting its reports.
This audit writes elsewhere. V2 rebuilds scores before deciding and refuses
to overwrite measured arms. Repeated language, trivial negatives and a
single labeled passage per positive are dataset limitations. The result
does not measure final answer correctness or resistance to false evidence.

## Recheck from the repository root

For the GPU replay below, use a separate checkout at `eac9a27` with the
[original setup](../docs/reproduce.md) through download only.
The first command below also works without weights with the sibling present.

```bash
python3 audit_v1.py
sha256sum -c freeze.sha256
sha256sum -c model.sha256
sha256sum -c results/export.sha256
mkdir -p .local/audit
.venv/bin/python - <<'PY'
import json, lab
from pathlib import Path
for split in ["held", "validation"]:
    report = lab.run(split, "adapted")
    Path(f".local/audit/{split}.json").write_text(json.dumps(report))
PY
python3 audit_v1.py --replay
```
