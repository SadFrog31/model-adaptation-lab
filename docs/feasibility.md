# Feasibility and boundary

WSL, Python 3.12.3, uv 0.11.29, SQLite FTS5, i5-10400F (6 cores),
15 GiB RAM and 939 GiB free disk. Host nvidia-smi showed RTX 3060
12,288 MiB, 1,234 MiB used, driver 615.71.08. The restricted sandbox
blocks GPU access. Windows Ollama already hosts Qwen 3.5 9B Q4_K_M
and nomic embeddings. The Linux loopback endpoint was unavailable.

The [assistant revision](https://github.com/SadFrog31/local-knowledge-assistant/tree/181b32ad5f1bed7b89449f59c004b058e6a54d61)
uses answer.candidates (word extraction, stop list), retrieval.search
(quoted FTS5 AND, BM25, deterministic ties, limit ten), then clips context
and calls a Windows Ollama allowlisted answer selector. Its evaluation.py
scores before clipping. We isolate the default lexical path. The earlier
v1 results are published, so use fresh families. Neither embedding retrieval
nor final answers are under test.

Use a separate local Transformers rewrite stage, leaving the Ollama
selector untouched. It accepts plain questions and emits text for candidates.
The [Qwen2.5 0.5B Instruct card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
lists Apache-2.0 and native Transformers support. Keep the upstream
[license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE)
and applicable notices with any future distribution and mark changes.
No weights distributed here. See model.rev and model.sha256.
[Qwen2 causal LM](https://huggingface.co/docs/transformers/model_doc/qwen2)
supports masked labels. [PEFT](https://huggingface.co/docs/peft/developer_guides/checkpoint)
supports LoRA merge and save. Use BF16 (~1 GB base), small batches and
FP32 trainable adapters. Reload merged safetensors with the same
[Transformers runtime](https://huggingface.co/docs/transformers/main_classes/model).
No low-bit conversion needed. No claim of GGUF or direct Ollama adapter
compatibility. [Ollama import](https://docs.ollama.com/import) has
architecture-specific constraints. Concurrent serving with the answer model
remains untested.
