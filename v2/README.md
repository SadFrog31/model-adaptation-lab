# Robustness v2 — pause integration

The unchanged LoRA model recovered three more clear requests than original
search, all requests for Python definitions. It missed every new paraphrase
and sent three unsupported requests to potentially misleading evidence.
**Keep original retrieval in the assistant.** Its paraphrase misses remain
a real limitation. Neither rewrite strategy clears the integration criteria.

[Preregistration](protocol.md) · [Decision and paired IDs](decision.json) ·
[Replay instructions](reproduce.md) · [V1 audit](../audit/README.md)

## Results

Cases, metrics, thresholds, export manifest and runner were frozen at
[3df413d](https://github.com/SadFrog31/model-adaptation-lab/commit/3df413d)
before executing any v2 query. Three runs per arm agreed on every rewrite
and ranking with no execution errors. The scorer replayed all 540 searches.
Only the 32 clear requests contribute to recall and MRR. Latency pools
180 observations per arm across all 60 requests.

| Query log | R@1 | R@3 | R@5 | MRR@10 | p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](original.json) | 14/32 | 14/32 | 14/32 | .4375 | 0.34 / 0.49 |
| [Prompted](prompt.json) | 11/32 | 13/32 | 13/32 | .3750 | 177.53 / 314.38 |
| [Adapted](adapted.json) | 15/32 | 17/32 | 17/32 | .5000 | 184.53 / 302.66 |

| Method | Direct @3 | Paraphrase @3 | Code @3 | Both interpretations @3 | Unsupported with hits ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 12/12 | 0/12 | 2/8 | 6/12 | 0/16 |
| Prompted | 7/12 | 2/12 | 4/8 | 7/12 | 5/16 |
| Adapted | 12/12 | 0/12 | 5/8 | 6/12 | 3/16 |

No ambiguous query returned exactly one relevant section. The remaining
queries missed both. Empty retrieval on unsupported requests was 16, 11
and 13 respectively. A nonempty result bypasses the early no-hit shortcut.
Whether a downstream model would decline to answer remains unknown.

## Post-hoc controls

After seeing the model results, I tested two simpler alternatives on the
same cases. These exploratory controls were outside the frozen study.
Run `python3 baselines.py` from the lab root to regenerate the
[counts and case IDs](posthoc.json) with the pinned index.

| Method | Clear hits @3 /32 | Code @3 /8 | Paraphrases @3 /12 | Unsupported with hits /16 |
|---|---:|---:|---:|---:|
| Original AND | 14 | 2 | 0 | 0 |
| LoRA + AND | 17 | 5 | 0 | 3 |
| First snake_case identifier + AND | 20 | 8 | 0 | 4 |
| Original words + OR | 30 | 8 | 10 | 16 |

The regex keeps the original query when there is no identifier. It recovers
every code lookup and also strips useful qualifiers from four unsupported
requests. OR preserves the question and broadens matching. It retrieves
something for every unsupported request. Neither control justifies a
deployment change. LoRA has yet to show a benefit over simple extraction
on independently written questions. The 12 ambiguous requests remain in
the original study and are excluded from this comparison.

## How much is noise

Run `python3 stats.py` for Wilson 95% intervals and exact two-sided sign
tests on paired top-three changes over the 32 clear requests. These are
supplementary: the frozen gate uses counts, and the decision is unchanged.

| Comparison | Wins / losses | Sign test p |
|---|---:|---:|
| LoRA vs original | 3 / 0 | 0.25 |
| LoRA vs prompted | 6 / 2 | 0.289 |
| Prompted vs original | 4 / 5 | 1.0 |
| Identifier rule vs original (post hoc) | 6 / 0 | 0.031 |
| Identifier rule vs LoRA (post hoc) | 3 / 0 | 0.25 |

LoRA's gain over original search is within what chance would produce on
these cases. The identifier rule is the only comparison below 0.05, but it
was chosen after seeing the results, so it needs fresh, preregistered
questions before it can support an integration decision. Clear-hit
intervals are wide: LoRA's 17/32 spans 0.36–0.69.

## Where the score came from

- Against original search the adapter won 3, lost 0 and tied 29 clear cases.
  “Find the body of stitch_glyphs.” became `stitch_glyphs`. Strict AND
  matching then found the definition. Prompting produced `stitch_glyph_body`.
- Against prompting the adapter won 6, lost 2 and tied 24. Five wins were
  direct lookups original search already solved. Prompting found the orchid
  and pigment paraphrases using just `spray` and `water`. Broad terms can
  succeed by chance in a small corpus. The adapter lost both.
- Even a top-three hit can hide lost specificity. For the hikers' permit
  the adapter dropped “hikers” and returned the guide section first.
  On “Who maintains split_skein?” it kept only the identifier. The source
  contains an implementation and no maintainer. On the other two unsupported
  matches the documents omit the inspection hour and permit price.
- The adapted model passed latency and net-gain thresholds. Its 53.1%
  recall at three and five, .50 MRR, 6/12 full ambiguous coverage and
  3/16 unsupported exposures fail the absolute gates. It also trails
  prompting on ambiguity and original search on unsupported exposure.

These are descriptive results from a small authored challenge. V2 changes
the corpus, language and task mix together, so it cannot isolate causes
or estimate production performance. Code cases are especially easy to
retrieve once the identifier survives. Any later integration decision
needs independent queries and explicit answer-level abstention testing.
No training, prompt edits, external inference or sibling changes occurred.
