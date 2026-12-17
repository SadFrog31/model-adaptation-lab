# Changelog

Dates are commit dates. The current record is [v2/README.md](v2/README.md).

## Planned (not started)

- Confirm the post-hoc identifier and OR baselines on new, independently written cases.

## 2026-12-15

- Added intervals and sign tests for v2 comparisons; mapped the repository.

## 2026-12-14

- Compared LoRA with post-hoc identifier and OR baselines (identifier rule 20/32 vs LoRA 17/32).

## 2026-12-13

- Pinned model provenance; benchmarked prompted rewriting; ran a bounded LoRA pilot and froze the held protocol.
- Audited v1 template overlap (the 80/80 result came from overlapping templates).
- Froze the v2 robustness study; paused integration after LoRA failed the robustness and unsupported-query gates.
- Moved to patched Torch and Transformers; CPU replay of frozen studies in CI; MIT license.
