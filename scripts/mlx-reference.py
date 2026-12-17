"""Greedy reference IDs and logits from mlx-lm for an MLX model directory.

Every BF16 or F16 parameter, including quantization scales and biases, is
cast to F32 and the model runs on the CPU, so the logits are comparable to Libellula's
F32 path. Needs `pip install mlx mlx-lm` on Apple Silicon.

Usage: python3 scripts/mlx-reference.py MODEL_DIR TOKENS PROMPT [PROMPT ...]
"""
import json
import sys

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm import load


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    path, tokens, prompts = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    mx.set_default_device(mx.cpu)
    model, tokenizer = load(path)
    model.update(tree_map(
        lambda p: p.astype(mx.float32) if p.dtype in (mx.bfloat16, mx.float16) else p,
        model.parameters()))
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        out, logits = [], []
        for _ in range(tokens):
            scores = model(mx.array([ids + out]))[0, -1]
            best = int(mx.argmax(scores).item())
            out.append(best)
            logits.append(round(float(scores[best].item()), 4))
        print(json.dumps({"prompt": prompt, "prompt_ids": ids, "ids": out, "logits": logits,
                          "text": tokenizer.decode(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
