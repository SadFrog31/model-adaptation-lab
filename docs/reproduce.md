# Reproduction

Use Linux or WSL with Git, curl, uv, Python 3.12 with FTS5, an NVIDIA
driver compatible with cu128 and BF16 hardware. Run from this repository
in a disposable clone. Reports are overwritten. Reserve 15 GiB for the
environment, download cache and checkpoints. Expect timing differences.
GPU kernels may vary across machines even with the same seed.

## Audit without model downloads

If needed, clone the assistant alongside the lab. Its checkout may remain
on any branch containing the pinned commit. Only git show reads its blobs.

```bash
git clone https://github.com/SadFrog31/local-knowledge-assistant.git ../local-knowledge-assistant
sha256sum -c freeze.sha256
python3 -m unittest -v
python3 gate.py
```

Skip the clone if already present. Tests rebuild the synthetic SQLite
index, replay saved queries, check passage IDs and scores and verify
report consistency. They do not rerun inference. To inspect generated
questions, provenance and reference spans locally, run

```bash
python3 -c 'import dataset,json; print(json.dumps(dataset.generate()[1],indent=2))'
```

## Download once

```bash
set -eu
uv sync --locked --python 3.12
.venv/bin/ruff check .
mkdir -p .local/base
rev=$(cat model.rev)
while read -r hash path; do
  curl -fsSL --retry 3 "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$rev/${path##*/}" -o "$path"
done < model.sha256
sha256sum -c model.sha256
```

## Run offline

```bash
set -eu
.venv/bin/python model.py > results/probe.json
for arm in original prompt; do
  .venv/bin/python lab.py validation "$arm"
done
python3 -c 'import gate; print(gate.pilot())'
timeout 900 .venv/bin/python train.py
.venv/bin/python lab.py validation adapted
sha256sum -c freeze.sha256
sha256sum .local/merged/* > results/export.sha256
for arm in original prompt adapted; do
  .venv/bin/python lab.py held "$arm"
done
python3 gate.py > results/decision.json
python3 -m unittest -v
cat results/decision.json
```

The recorded export hashes identify the original local files. A new run
may differ. Inspect the raw queries and paired results before interpreting
any change. The held split is now public and spent. Use fresh data for
future model or prompt selection.
