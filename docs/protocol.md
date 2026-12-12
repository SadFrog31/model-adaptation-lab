# Protocol v1

Original synthetic English fixtures in dataset.py, authored for this lab
without user data or model-generated labels. Deterministic service names,
templates, units and values generate 120 files, 420 indexed passages.
Train, validation and held use 30, 10 and 20 distinct service families
respectively. Enforce unique normalized questions, targets and IDs.
Every family has one exact, paraphrase, Python, similar-section and absent
query. Each positive points to a single whole passage by path, digest
and inclusive lines. The first Python passage includes the blank line.
All documents are searchable in every split. Only training pairs go to
the optimizer. Repeated templates and formulaic labels limit external validity.

Use the original question or a single greedy rewrite with the same five-shot
prompt and 16 new token cap, no fallback. Pass only the question to the model.
After one warmup, run three ordered passes per arm in independent processes.
Measure wall time including tokenization, decoding and retrieval, excluding
load and indexing. Pool timings including absent queries. Record median,
nearest-rank p95, peak Linux process RSS and peak allocated PyTorch CUDA
memory (excludes driver and allocator reserve). Report per-pass quality
and compare paired IDs. Errors count as misses. Any unstable ranking,
missing row or error blocks adoption. Ignore absent cases for recall
and MRR, count their nonempty results separately as exposure to false
evidence. No generation or abstention claims.

Pilot only after successful merge/reload and error-free validation prompt
p95 <= 1000 ms, if at least two answerable validation misses have
retrievable training-style targets. One fixed run. No selection on held.
For adoption require 80 answerable and 20 absent held questions,
Recall@3 >= .85, Recall@5 >= .90, MRR@10 >= .70, p95 <= 1000 ms,
peak CUDA allocation <= 4096 MiB and, against BOTH original and prompt,
at least four additional top-three hits, at most one exact loss in net
count, MRR loss <= .02 and no increase in absent nonempty count.
Otherwise retain current retrieval. This is a gate for further integration
testing only. No deployment.
