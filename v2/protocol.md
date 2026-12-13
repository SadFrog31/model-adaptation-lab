# Robustness v2 preregistration

One prospective synthetic English challenge. No training, prompt selection,
new demonstrations, filtering, retries for quality, model changes or fallback.
The original frozen lab, sibling pin, five-shot prompt, greedy settings and
local BF16 exports apply. The model receives only a question plus the fixed
system message. There are no reference rewrites. All fixtures and labels
were newly authored for this audit before measuring any arm.

## Data

[cases.json](cases.json) has 12 rows, each giving a domain, heading and body
A, heading and body B, a direct request for A, a paraphrase for B, a broad
query compatible with both and an unsupported near-match. Alternate A/B
order in Markdown. [code.json](code.json) gives eight unfamiliar functions,
return expressions, implementation requests and four optional questions
about missing metadata. The 20 files contain 32 complete passages.
Gold references use frozen file content and inclusive two-line sections.
New domains range from textile tension to vessel dues. Vocabulary is new
relative to v1 examples. Pretraining exposure is unknown. This is a small
stress test with related questions per domain and no independent annotation.

## Score and gate

Run each arm in a separate process, one warmup, three ordered passes.
Use lab.measure and the actual assistant indexer and candidate ranking.
Reject incomplete, erroneous or unstable runs. Replay every saved search,
validate ranks and recompute scores. Take quality once per unique case.
Pool all 180 timings per arm for median and nearest-rank p95 including
rewriting and retrieval, excluding load and indexing.

- Primary 32 clear requests (12 direct, 12 paraphrases, 8 code). Count
  one labeled passage each. Report Recall@1/3/5 and mean reciprocal rank
  up to ten. Misses score zero. Pair top-three changes by ID.
- Separate 12 ambiguous requests. Require both plausible passages in the
  top three for full coverage. Record partial coverage separately.
- Separate 16 unsupported requests. Count any returned candidate as exposure
  to unsupported evidence. Empty retrieval preserves the early abstention
  path. No final answers or model abstentions are measured.

Advance to integration testing only if all checks pass. Preserve the v1
quality floors (Recall@3 >= .85, Recall@5 >= .90, MRR@10 >= .70,
p95 <= 1000 ms). Require both interpretations for at least 9/12 ambiguous
requests and exposure on at most 2/16 unsupported requests. These are
prospective screening thresholds, not statistical guarantees. Against
each comparator require at least two net additional clear hits at three
(rounding the five-point gain up), no net direct loss, no decrease in full
ambiguous coverage and no increase in exposure. Otherwise pause integration.
