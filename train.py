"""One completion-only pilot. Run with timeout 900."""

import json
import random
from pathlib import Path
from time import perf_counter

from dataset import generate
from gate import pilot
from model import adapter, export, load, prefix, rewrite, torch


def batch(tok, examples):
    inputs = []
    labels = []
    for c in examples:
        question = prefix(tok, c["question"])
        answer = tok.encode(c["target"], add_special_tokens=False) + [tok.eos_token_id]
        inputs.append(question + answer)
        labels.append([-100] * len(question) + answer)
    width = max(map(len, inputs))
    if width > 256:
        raise ValueError("Sequence bound")

    def pad(rows, value):
        return torch.tensor(
            [r + [value] * (width - len(r)) for r in rows], device="cuda"
        )

    ids = pad(inputs, tok.pad_token_id)
    return {
        "input_ids": ids,
        "attention_mask": ids.ne(tok.pad_token_id),
        "labels": pad(labels, -100),
    }


def main():
    recovered = pilot()
    train = [c for c in generate()[1] if c["split"] == "train"]
    if len(train) != 150:
        raise ValueError("Unexpected size")
    net, tok = load()
    net = adapter(net).train()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0003, weight_decay=0)
    rng = random.Random(31)
    losses = []
    start = perf_counter()
    for epoch in range(3):
        rng.shuffle(train)
        for i in range(0, len(train), 5):
            opt.zero_grad(set_to_none=True)
            loss = net(**batch(tok, train[i : i + 5]), use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        print(epoch + 1, losses[-1], flush=True)
    stats = {
        "seconds": perf_counter() - start,
        "trainable": sum(p.numel() for p in params),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "losses": losses,
        "validation_headroom": recovered,
    }
    net.eval()
    net.save_pretrained(".local/adapter")
    path = Path(".local/merged")
    qs = [c["question"] for c in train[:10]]

    def probe(m, t):
        return [rewrite(m, t, q) for q in qs]

    stats["adapter"] = probe(net, tok)
    merged = export(net, tok, path)
    stats["merged"] = probe(merged, tok)
    fresh, newtok = load(path)
    if any(
        prefix(tok, c["question"]) != prefix(newtok, c["question"])
        for c in generate()[1]
    ):
        raise ValueError("Tokenizer mismatch")
    stats["reloaded"] = probe(fresh, newtok)
    if stats["merged"] != stats["reloaded"]:
        raise ValueError("Reload mismatch")
    Path("results/training.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
