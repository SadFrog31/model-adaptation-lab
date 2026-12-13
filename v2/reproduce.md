# Reproduce v2 without touching v1

Run from the lab root with Python 3.12 and FTS5, plus the
[pinned assistant repository alongside it](../docs/reproduce.md).
No model files are needed to check the published runs.

```bash
sha256sum -c v2/freeze.sha256
python3 frozen.py | diff - v2/decision.json
python3 -m unittest -v
```

For fresh inference use the original machine or a copy of the exact
ignored base and merged directories. Git contains hashes only. The lab
does not distribute weights. Rebuilding an adapter would be a different
experiment. The runner verifies the freeze and model files and rejects
existing arm reports. These commands create a separate replay tree from
the pre-run commit so neither set of published results can be replaced.

```bash
set -eu
sha256sum -c model.sha256
sha256sum -c results/export.sha256
lab_root=$PWD
replay=$(mktemp -d)
mkdir "$replay/lab"
git archive 3df413d | tar -x -C "$replay/lab"
ln -s "$lab_root/../local-knowledge-assistant" "$replay/local-knowledge-assistant"
cd "$replay/lab"
mkdir .local
ln -s "$lab_root/.local/base" .local/base
ln -s "$lab_root/.local/merged" .local/merged
for arm in original prompt adapted; do
  "$lab_root/.venv/bin/python" robustness.py "$arm"
done
python3 robustness.py score
```

These historical commands assume the original locked environment at eac9a27. Replays can differ in latency.
Inspect per-case queries, ordered hit IDs and the paired comparisons.
Do not use these now-public cases to select another model or prompt.
