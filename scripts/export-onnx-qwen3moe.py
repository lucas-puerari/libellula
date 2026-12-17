"""Export a Qwen3 mixture-of-experts safetensors directory to ONNX for CPU.

The ONNX Runtime GenAI builder (see scripts/onnx-builder-requirements.txt)
has no Qwen3 MoE class. This one reuses its Qwen3 attention and its generic
QMoE path, as its LFM2-MoE class does: experts become one QMoE node with
interleaved gate and up rows and symmetric block-quantized codes, and the
router a quantized MatMul whose logits QMoE turns into softmax top-k
weights, renormalized like Qwen3's norm_topk_prob.

Usage: python3 -I scripts/export-onnx-qwen3moe.py HF_DIR OUT_DIR int4|int8 BLOCK_SIZE
"""
import os
import sys
import tempfile

import onnxruntime_genai.models

# The builder imports its modules as top-level packages.
sys.path.insert(0, os.path.dirname(onnxruntime_genai.models.__file__))

import builder  # noqa: E402
from builders.qwen import Qwen3Model  # noqa: E402


class Qwen3MoeModel(Qwen3Model):
    def __init__(self, config, io_dtype, onnx_dtype, ep, cache_dir, extra_options):
        sparse_step = getattr(config, "decoder_sparse_step", 1)
        if not config.norm_topk_prob or config.mlp_only_layers or sparse_step != 1:
            raise NotImplementedError("only Qwen3 MoE with every layer sparse and norm_topk_prob")
        super().__init__(config, io_dtype, onnx_dtype, ep, cache_dir, extra_options)
        self.moe_intermediate_size = config.moe_intermediate_size
        self.moe_attrs["activation_type"] = "swiglu"
        self.moe_attrs["swiglu_fusion"] = 1
        self.moe_attrs["normalize_routing_weights"] = True

    def get_moe_module(self, layer_id, layer):
        return layer.mlp

    def make_moe(self, layer_id, moe, root_input):
        self.make_interleaved_swiglu_moe_preprocessing(layer_id, moe, self.moe_intermediate_size)
        router = f"/model/layers.{layer_id}/moe/router"
        matmul = self.make_matmul(moe.gate, f"{router}/MatMul", root_input)
        experts = self.moe_attrs["num_experts"]
        self.make_reshape(
            f"{router}/Reshape",
            [f"{matmul}/output_0", f"/model/constants/INT64/{[-1, experts]}"],
            dtype=self.io_dtype,
            shape=self.make_moe_router_shape(),
        )
        names = self.make_moe_expert_names(layer_id)
        name = f"/model/layers.{layer_id}/moe/{self.moe_attrs['op_type']}"
        self.make_moe_op(
            name,
            root_input=root_input,
            router_probs=f"{router}/Reshape/output_0",
            weight1=names["gate_up_weight"],
            scales1=names["gate_up_scales"],
            bias1=names["gate_up_bias"],
            weight2=names["down_weight"],
            scales2=names["down_scales"],
            bias2=names["down_bias"],
        )
        self.layernorm_attrs["skip_input"] = f"{name}/output_0"


def main():
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    source, output, precision, block = sys.argv[1:]
    with tempfile.TemporaryDirectory() as cache:
        extra = [f"block_size={block}", f"qmoe_block_size={block}"]
        options = builder.parse_extra_options(None, source, output, precision, "cpu", cache, extra)
        # Dispatch to the Qwen3 class, swapped for the MoE one. The weights
        # still load with the architecture of the directory's config.json.
        config = options["hf_details"]["hf_config"]
        if config.architectures != ["Qwen3MoeForCausalLM"]:
            raise SystemExit(f"{source} is not a Qwen3 MoE model")
        config.architectures = ["Qwen3ForCausalLM"]
        builder.Qwen3Model = Qwen3MoeModel
        builder.create_model(None, source, output, precision, "cpu", cache, **options)


if __name__ == "__main__":
    main()
