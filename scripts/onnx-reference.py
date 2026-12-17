"""Greedy reference IDs and logits from ONNX Runtime GenAI for a model directory.

The model runs from a temporary copy whose MatMulNBits nodes use
accuracy_level 0, so activations stay in F32 as in Libellula. Needs
`pip install onnx onnxruntime-genai`.

Usage: python3 scripts/onnx-reference.py MODEL_DIR TOKENS PROMPT [PROMPT ...]
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime_genai as og


def f32_copy(source, target):
    # External data stays where it is: the copy keeps its file name.
    model = onnx.load(os.path.join(source, "model.onnx"), load_external_data=False)
    for node in model.graph.node:
        for attribute in node.attribute:
            if node.op_type == "MatMulNBits" and attribute.name == "accuracy_level":
                attribute.i = 0
    onnx.save(model, os.path.join(target, "model.onnx"))
    for name in os.listdir(source):
        if name != "model.onnx" and not os.path.isdir(os.path.join(source, name)):
            shutil.copy(os.path.join(source, name), target)


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    path, tokens, prompts = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    with tempfile.TemporaryDirectory() as copy:
        f32_copy(path, copy)
        model = og.Model(copy)
        tokenizer = og.Tokenizer(model)
        for prompt in prompts:
            ids = [int(i) for i in tokenizer.encode(prompt)]
            params = og.GeneratorParams(model)
            params.set_search_options(do_sample=False, max_length=len(ids) + tokens)
            generator = og.Generator(model, params)
            generator.append_tokens(ids)
            out, logits = [], []
            for _ in range(tokens):
                scores = np.asarray(generator.get_output("logits"))[0, -1]
                best = int(np.argmax(scores))
                out.append(best)
                logits.append(round(float(scores[best]), 4))
                generator.append_tokens([best])
            print(json.dumps({"prompt": prompt, "prompt_ids": ids, "ids": out, "logits": logits,
                              "text": tokenizer.decode(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
