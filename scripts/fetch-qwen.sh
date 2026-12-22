#!/usr/bin/env bash
# Fetch the optional test checkpoint. The beta archive never includes weights.
set -euo pipefail
cd "$(dirname "$0")/.."

# Usage: fetch-qwen.sh [0.6B|0.6B-Q2_K|0.6B-Q3_K_M|4B|8B|32B|30B-A3B|2.5-0.5B|2.5-72B|0.6B-MLX|2.5-0.5B-MLX|0.6B-HF|2.5-0.5B-HF|30B-A3B-HF-parts|30B-A3B-MLX-parts|0.6B-ONNX].
# Each checkpoint is pinned by revision and SHA-256. The MLX, HF and ONNX
# ones are directories of weights, config and tokenizer. 32B (Q6_K, 25 GiB) and 2.5-72B (Q4_K_M,
# 44 GiB) exceed the RAM of a 24 GB machine, for streaming tests.
size=${1:-0.6B}
repo="unsloth/Qwen3-$size-GGUF"
name="Qwen3-$size-Q4_K_M.gguf"
case "$size" in
    0.6B)
        revision=50968a4468ef4233ed78cd7c3de230dd1d61a56b
        expected=ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
        ;;
    0.6B-Q2_K | 0.6B-Q3_K_M)
        # The same checkpoint with Q2_K and Q3_K tensors, mixed with Q4_K and Q6_K.
        repo=unsloth/Qwen3-0.6B-GGUF
        name=Qwen3-$size.gguf
        revision=50968a4468ef4233ed78cd7c3de230dd1d61a56b
        if [[ $size == 0.6B-Q2_K ]]; then
            expected=26d035ea15c4a2853e8d20ffc56a76f6164e17dbb6c9e532c5766700c404519d
        else
            expected=30bb9f9222cf58c076277879881a24e7127a10be32076d76d8c70f8defc01f5d
        fi
        ;;
    4B)
        revision=22c9fc8a8c7700b76a1789366280a6a5a1ad1120
        expected=f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a
        ;;
    8B)
        revision=a6adef130ffb23ddaf1a62fec9dced968c9bc482
        expected=120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4
        ;;
    32B)
        revision=931c84066f88693a02ab8de820cfcd066d913241
        expected=47eb3b57d774b7c4f730d3ca1d63c987e03a4c19c925145b777fdd530da4c447
        name=Qwen3-32B-Q6_K.gguf
        ;;
    30B-A3B)
        # Mixture of experts: 128 experts, 8 used per token.
        repo=unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF
        name=Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
        revision=eea7b2be5805a5f151f8847ede8e5f9a9284bf77
        expected=6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0
        ;;
    2.5-0.5B)
        repo=Qwen/Qwen2.5-0.5B-Instruct-GGUF
        name=qwen2.5-0.5b-instruct-q4_k_m.gguf
        revision=9217f5db79a29953eb74d5343926648285ec7e67
        expected=74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db
        ;;
    2.5-72B)
        repo=bartowski/Qwen2.5-72B-Instruct-GGUF
        name=Qwen2.5-72B-Instruct-Q4_K_M.gguf
        revision=d43fd973131bce821f41e2df3c78c6fe15c5627a
        expected=e4c8fad16946be8cf0bbf67eb8f4e18fc7415a5a6d2854b4cda453edb4082545
        ;;
    0.6B-MLX)
        repo=mlx-community/Qwen3-0.6B-4bit
        name=Qwen3-0.6B-MLX-4bit
        revision=73e3e38d981303bc594367cd910ea6eb48349da8
        files=(
            "config.json 15d3ac26c043ae477273ed5802ee0f0b33bb14f18c9d3dd70910c02d906e3f1f"
            "model.safetensors 392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2"
            "tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
        )
        ;;
    2.5-0.5B-MLX)
        repo=mlx-community/Qwen2.5-0.5B-Instruct-4bit
        name=Qwen2.5-0.5B-Instruct-MLX-4bit
        revision=a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3
        files=(
            "config.json b045e57ea90b8f1b35f89f954b176a5c1faa02bd0af2c89bcec191239d66cef4"
            "model.safetensors ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153"
            "tokenizer.json a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf"
        )
        ;;
    0.6B-HF)
        # Unquantized BF16 safetensors as published by Qwen.
        repo=Qwen/Qwen3-0.6B
        name=Qwen3-0.6B-HF
        revision=c1899de289a04d12100db370d81485cdf75e47ca
        files=(
            "config.json 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
            "model.safetensors f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
            "tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
        )
        ;;
    2.5-0.5B-HF)
        repo=Qwen/Qwen2.5-0.5B-Instruct
        name=Qwen2.5-0.5B-Instruct-HF
        revision=7ae557604adf67be50417f59c2c2f167def9a775
        files=(
            "config.json 18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
            "model.safetensors fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
            "tokenizer.json c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
        )
        ;;
    30B-A3B-HF-parts)
        # The shards holding the embedding, layers 0 and 1, the final norm
        # and the head; scripts/truncate-safetensors.py keeps two layers.
        repo=Qwen/Qwen3-30B-A3B
        name=Qwen3-30B-A3B-HF-parts
        revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
        files=(
            "config.json 2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297"
            "model.safetensors.index.json df0d481ec595c55a0ba58426d517390c6214a566ec4ff1c8fc4bbce9f57b3c24"
            "model-00001-of-00016.safetensors 454e77b346a61bfb201d54df60e15158838cf930617ee135113556204f2802b5"
            "model-00016-of-00016.safetensors 0c979e314faf06e94a5e1841abd285d4e26e763c79c1abe7710d543192d9da48"
            "tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
        )
        ;;
    30B-A3B-MLX-parts)
        repo=mlx-community/Qwen3-30B-A3B-4bit
        name=Qwen3-30B-A3B-MLX-parts
        revision=d388dead1515f5e085ef7a0431dd8fadf0886c57
        files=(
            "config.json 5a5fdac36fffb64ead4a539e0cd4ca865105a01298d62f3346e407c25e6ff3e6"
            "model.safetensors.index.json d8c5294637ef27a946db4c76f708895fa4907f96e93d5a0c8c0f1ca995ec9db9"
            "model-00001-of-00004.safetensors 18e9a14cae093ba31a9033f065a9815d048dd46ee5b3550a4804f0c11edc5d40"
            "model-00004-of-00004.safetensors 2d41885ffa0a1f4edd67def6208573d92afdbbf6f49eee39a13a16fb89bad956"
            "tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
        )
        ;;
    0.6B-ONNX)
        # ONNX Runtime GenAI export with 4- and 8-bit MatMulNBits weights.
        repo=onnx-community/Qwen3-0.6B-ONNX
        name=Qwen3-0.6B-ONNX-int4
        revision=79346d370dfae34801d26993fda9ae2372900fd0
        prefix=onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128/
        files=(
            "config.json 136fdc6ed4513075b60c40cd6e2ed6b302c7baee595c6fa82c46b1fbf72d6cf2"
            "genai_config.json 67348085a5b994a6b6d94e56e395e675d8ef4732c3c46ff75de30a541489fd3f"
            "model.onnx 35fe34321ea9b1eaa43dfa648dd199903d01d93f97dc2b24fe1d16079ebea957"
            "tokenizer.json 979d160e081df25a1bf7f4e2e8f4c441b5dfdc9a8e84aec9f32e80445e1b59b8"
            "tokenizer_config.json bfd13b57b2e0c2cb582f311c0895f077d16a868c0dc61e4dbbba544a835341d6"
        )
        ;;
    *)
        echo "Unknown size $size. Use 0.6B, 0.6B-Q2_K, 0.6B-Q3_K_M, 4B, 8B, 32B, 30B-A3B, 2.5-0.5B, 2.5-72B, 0.6B-MLX, 2.5-0.5B-MLX, 0.6B-HF, 2.5-0.5B-HF, 30B-A3B-HF-parts, 30B-A3B-MLX-parts or 0.6B-ONNX." >&2
        exit 2
        ;;
esac
if command -v sha256sum >/dev/null; then
    hash=(sha256sum)
else
    hash=(shasum -a 256)
fi

verify() {
    local digest
    digest=$("${hash[@]}" < "$1") || return 1
    [[ ${digest%% *} == "$expected" ]]
}

# Download one file of $repo at $revision to $2 unless it already verifies.
fetch() {
    local file=$1 dest=$2 url="https://huggingface.co/$repo/resolve/$revision/${prefix:-}$1"
    if [[ -e "$dest" || -L "$dest" ]]; then
        if [[ -f "$dest" ]] && verify "$dest"; then
            echo "Verified $dest"
            return 0
        fi
        echo "Cannot verify $dest. Move it aside before retrying." >&2
        exit 1
    fi
    mkdir -p "$(dirname "$dest")"
    # Leave room for swap, which macOS grows on the same volume under memory pressure.
    local size_bytes free_bytes
    size_bytes=$(curl --disable --fail --silent --location --head --proto '=https' "$url" \
        | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n + 0 }')
    free_bytes=$(( $(df -Pk "$(dirname "$dest")" | awk 'NR == 2 { print $4 }') * 1024 ))
    if (( size_bytes + (6 << 30) > free_bytes )); then
        echo "Need $(( (size_bytes >> 30) + 6 )) GiB free for $file, have $(( free_bytes >> 30 )) GiB." >&2
        exit 1
    fi
    part=$(mktemp "$dest.part.XXXXXXXX")
    trap 'rm -f "$part"' EXIT
    trap 'exit 1' HUP INT TERM
    curl --disable --fail --location --proto '=https' --proto-redir '=https' \
        --retry 3 --connect-timeout 30 --output "$part" "$url"
    if ! verify "$part"; then
        echo "SHA-256 mismatch for $file. Discarding the download." >&2
        exit 1
    fi
    # A hard link publishes the complete file without replacing a concurrent download.
    ln "$part" "$dest"
    rm -f "$part"
    echo "Verified $dest"
}

if [[ -n "${files+set}" ]]; then
    for entry in "${files[@]}"; do
        expected=${entry#* }
        fetch "${entry%% *}" ".local/models/$name/${entry%% *}"
    done
else
    fetch "$name" ".local/models/$name"
fi
