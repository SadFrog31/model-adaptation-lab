"""Verify the original manifests with their original lock in a temporary tree."""

import subprocess
import sys
import tempfile
from pathlib import Path


def verify(*, score=False):
    source = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "lab"
        root.mkdir()
        for path in source.iterdir():
            if path.name.startswith(".") or path.name in ("uv.lock", "pyproject.toml"):
                continue
            (root / path.name).symlink_to(path)
        for name in ("uv.lock", "pyproject.toml"):
            (root / name).symlink_to(source / "historical" / (name + ".txt"))
        for manifest in ("v2/freeze.sha256", "freeze.sha256"):
            subprocess.run(
                ["sha256sum", "--quiet", "-c", manifest], check=True, cwd=root
            )
        if score:
            sibling = "local-knowledge-assistant"
            (root.parent / sibling).symlink_to(source.parent / sibling)
            subprocess.run(
                [sys.executable, "-B", "robustness.py", "score"], check=True, cwd=root
            )


if __name__ == "__main__":
    verify(score=True)
