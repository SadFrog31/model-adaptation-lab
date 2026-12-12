import os

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

BASE = Path(".local/base")
PROMPT = """Rewrite for SQLite full-text search. ALL terms must match one passage.
Return only 1-4 distinctive keywords. Preserve identifiers exactly. Remove filler.
Keep qualifiers that distinguish variants. Translate everyday wording into technical keywords.
Never answer the question. Examples:
How does run_checks handle errors? -> run_checks
What is the default gateway port? -> default gateway port
How long before the login expires? -> login timeout
Can I turn off tracing? -> disable tracing
Where are offline map costs documented? -> offline map costs"""


def load(path=BASE):
    set_seed(31)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    net = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    return net, tok


def prefix(tok, q):
    return tok.apply_chat_template(
        [{"role": "system", "content": PROMPT}, {"role": "user", "content": q}],
        add_generation_prompt=True,
    )


@torch.inference_mode()
def rewrite(net, tok, q):
    ids = torch.tensor([prefix(tok, q)], device="cuda")
    out = net.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=16,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tok.pad_token_id,
    )
    return tok.decode(out[0, ids.size(1) :], skip_special_tokens=True).strip()


def adapter(net):
    return get_peft_model(
        net,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0,
        ),
    )


def export(net, tok, path):
    merged = net.merge_and_unload(safe_merge=True).eval()
    merged.save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
    return merged


if __name__ == "__main__":
    net, tok = load()
    qs = [
        "How does reset_session work?",
        "How long is the proxy timeout?",
        "Where do I change the theme?",
    ]

    def probe(m, t):
        return [rewrite(m, t, q) for q in qs]

    before = probe(net, tok)
    # Exercise a nonzero merge without training.
    lora = adapter(net)
    with torch.no_grad():
        for name, p in lora.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.001)
    path = Path(".local/probe")
    old = net.model.layers[0].self_attn.q_proj.base_layer.weight.clone()
    merged = export(lora, tok, path)
    changed = int((old != merged.model.layers[0].self_attn.q_proj.weight).sum())
    expected = probe(merged, tok)
    actual = probe(*load(path))
    if not changed or expected != actual or not all(actual):
        raise RuntimeError("Export mismatch")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "changed_weights": changed,
                "questions": qs,
                "base": before,
                "merged": expected,
                "reloaded": actual,
            },
            indent=2,
        )
    )
