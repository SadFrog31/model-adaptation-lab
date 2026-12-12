# Milestone record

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
