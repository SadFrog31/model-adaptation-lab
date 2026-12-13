# Dependency maintenance, 2026-12-13

Use the root project for new verification. The [archived files](../historical/)
are byte copies from eac9a27, stored as text to avoid accidental installation.
The archived lock still has the baseline vulnerabilities. The original runs
used Torch 2.8.0+cu128, Transformers 4.57.3 and PEFT 0.18.0. Their logs,
environment records, model hashes and both freeze manifests are unchanged.
[Verification](../frozen.py) presents the archived lock at its original path
in temporary storage and checks the working tree against both manifests.
Running `sha256sum -c freeze.sha256` directly at the root will fail on the
maintained lock by design.

## Scan and exposure

With uv 0.11.29, `uv audit --locked` reported 93 records in 45 packages
scanned. Joining overlapping GHSA, CVE, BIT and PYSEC identifiers produced
[66 distinct advisories](advisories.md). After the first group 20 records
remained (14 distinct). The final scan found zero known vulnerabilities
and zero adverse statuses in 65 packages. No findings were suppressed.

| Dependency | Original | First group | Final |
| --- | --- | --- | --- |
| certifi | 2022.12.7 | 2026.11.20 | removed |
| requests | 2.28.1 | 2.34.2 | removed |
| urllib3 | 1.26.13 | 2.8.0 | removed |
| charset-normalizer | 2.1.1 | 3.5.3 | removed |
| idna | 3.4 | 3.22 | 3.22 |
| filelock | 4.2.4 | 4.5.2 | 4.5.2 |
| setuptools | 78.1.0 | 84.2.1 | 84.2.1 |

The CUDA index is now explicit for Torch only. The first update targeted
the Requests stack, lock handling and packaging. Hub 2.7.0 subsequently
replaced the Requests dependency chain with httpx2 and truststore.
Certificate trust, redirects, proxy credentials, IDNA processing and
decompression matter for online clients. The documented base download
uses curl. Saved-score verification uses local files, Git and SQLite.
Keep Hub and Torch caches private under `.local/` to limit lock path and
concurrency attacks. The lab does not build untrusted source distributions,
invoke PackageIndex or process Windows namespace metadata.

## ML compatibility and remaining uncertainty

- Torch 2.13.0 covers the [JIT advisory](https://github.com/advisories/GHSA-rrmf-rvhw-rf47)
  and the earlier [checkpoint fix](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p).
  The [cu128 index](https://download.pytorch.org/whl/cu128/torch/) lacks that
  CPython 3.12 Linux x86-64 wheel. The [cu130 index](https://download.pytorch.org/whl/cu130/torch/)
  provides it. WSL reported RTX 3060, driver 616.92 and CUDA driver API 13.4,
  above [NVIDIA's 580 minimum](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).
  The maintained runtime uses CUDA 13.0 and Triton 3.7.1. Qwen loading
  does not invoke the reported JIT, LSTM, sequence unpacking, LU, rotation
  or integer conversion examples.
- Transformers 5.27.1 covers the 5.10.0 chat template save fix and earlier
  config-loading fixes. Its metadata requires Hub >=2.4,<3 and tokenizers
  >=0.23.1,<0.24. Tokenizers 0.23.3 and PEFT 0.22.0 passed local checks
  with the existing Accelerate 1.16.0. The frozen loader uses the affected
  AutoModel API and the historical exporter saves tokenizer templates.
  Accept only verified local configs, templates and safetensors. No remote
  code, Trainer resume, LightGlue, pickle or X-CLIP conversion is needed.
  For Trainer the GHSA lists 5.0.0rc3 and PYSEC lists 5.0.0. For LightGlue
  PYSEC stops at 5.2.0 while the GHSA specifies a 5.5.0 fix.
- Three reports give last affected versions without explicit fixed releases.
  The new pins exceed those ranges. Keep rejecting PT2 archives
  ([CVE-2026-4538](https://osv.dev/vulnerability/PYSEC-2026-139), through 2.10.0),
  X-CLIP conversion inputs ([CVE-2025-14929](https://osv.dev/vulnerability/PYSEC-2025-217),
  through 5.0.0rc0) and remote custom generation modules
  ([CVE-2026-80047](https://github.com/advisories/GHSA-x9r9-c232-4q39), through 5.8.1).
  A clean scan alone cannot establish that these paths are safe.

## Recheck

Run from the root with Python 3.12 and the pinned sibling available.

```bash
set -eo pipefail
export UV_CACHE_DIR="$PWD/.local/uv" XDG_CACHE_HOME="$PWD/.local/cache"
export CUDA_CACHE_PATH="$PWD/.local/cuda" HF_HUB_OFFLINE=1
uv sync --locked --python 3.12
uv pip check
source .venv/bin/activate
python3 -m unittest
.venv/bin/ruff check .
python3 audit_v1.py
python3 frozen.py | diff - v2/decision.json
python3 decision.py
uv audit --locked
# Optional with both original local models and a BF16 GPU
python3 check_loading.py
```

The offline check loaded both models in BF16 on CUDA, attached a fresh
in-memory LoRA adapter to the base and matched 123 token IDs on one
synthetic input for both tokenizers. Transformers 5 defaults to a mapping,
so this check explicitly requests a list for the frozen prefix function.
The historical training and generation scripts still assume Transformers 4.
No training, generation, export or latency measurement was repeated.
Saved observations reproduced both decisions and the recommendation remains
**do not integrate**.
