# Historical v1 milestone record

**Superseded by [robustness v2](../v2/README.md). Do not integrate.**
See the [current review gate](../decision.py) and [verification commands](reproduce.md).

1. Hardware and licensing reviewed. Nonzero LoRA probe changed 377,371
   first-layer q_proj entries. Three greedy outputs agreed across BF16
   export and reload. Transformers 4.57.3 emits a Mistral regex warning on
   local reload. Its version check skips the Qwen exclusion for this version.
   Keep the original tokenizer and verify token IDs before evaluation.
2. Validation, three consistent passes. Original found 25/40 at rank one,
   prompt 29/40. Five Python and two paraphrase gains, one exact and two
   similar losses. No absent hits. Prompt p95 192 ms, peak CUDA 965 MiB.
   All eleven misses were retrievable with reference keywords. This checks
   headroom only. No validation labels enter training.
3. Data generation, separation and real-index tests passed. One bounded
   pilot authorized by the validation gate. Use seed 31, BF16 Qwen, rank 8
   LoRA q_proj and v_proj, alpha 16, dropout zero, AdamW lr 0.0003,
   weight decay 0, gradient norm cap 1, batch 5, max sequence 256,
   3 shuffled epochs (90 updates), completion-only loss including EOS.
   Stop on nonfinite loss or 15 minute training timeout. Use final checkpoint
   only. No retries for quality, sweep or low-bit conversion.
4. Completed 90 updates in 18.76 s (training loop), 540,672 trainable
   parameters, 2,915 MiB peak allocated CUDA. Ten training probes matched
   across adapter, merge and reload. All 300 input token sequences matched
   on reload including the chat template. Export validation found 39/40.
   Protocol, code and training settings were committed at f7ce5df.
   Freeze checksums cover those inputs before held scoring.
5. Held runs followed freeze commit baa5a9f. All gates passed. Three
   passes agreed, with p95 ranges of 0.40–0.49 ms original, 205–269 ms
   prompted and 233–256 ms adapted. Replaying saved queries against a
   fresh assistant index reproduced the rankings. Advance only to integration
   testing. Do not reuse these families for another held experiment.
