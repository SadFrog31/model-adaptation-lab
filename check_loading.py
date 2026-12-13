"""Offline CUDA compatibility check. No generation, training or export."""

import hashlib
import os
import subprocess
from functools import partial
from pathlib import Path

import frozen

# Match the token IDs from the original tokenizer on one synthetic input.
EXPECTED = "8c34ee00eb54efd4b2257f3910a291e0c3cdbf446136beb00b138e846532fdc5"


def main():
    os.environ.update(
        HF_HOME=".local/hf",
        TORCH_HOME=".local/torch",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    frozen.verify()
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "model.sha256", "results/export.sha256"],
        check=True,
    )
    import model
    from model import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires CUDA with BF16")
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    for path in (model.BASE, Path(".local/merged")):
        net, tok = model.load(path)
        # Transformers 5 returns a BatchEncoding by default.
        tok.apply_chat_template = partial(tok.apply_chat_template, return_dict=False)
        ids = model.prefix(tok, "Synthetic compatibility check")
        if hashlib.sha256(str(ids).encode()).hexdigest() != EXPECTED:
            raise RuntimeError(f"Unexpected token IDs for {path}")
        if net.dtype != torch.bfloat16 or net.device.type != "cuda":
            raise RuntimeError(f"Unexpected dtype or device for {path}")
        if path == model.BASE:
            net = model.adapter(net).eval()
        print(path, type(net).__name__, len(ids))
        del net, tok


if __name__ == "__main__":
    main()
