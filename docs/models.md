# Models and reference data

The released models `lambda-emulate` runs are not part of the repository.
This page says where each comes from, which of its files are read, how to
check them, and how the reference scores the runs are held against were
made. Treat every file as untrusted data. The crate parses them with its
own readers, and nothing in them is executed: it reads safetensors and
llama2.c's raw files, never a pickled checkpoint.

## The models

| model | repository on Hugging Face | revision | files read | licence |
|---|---|---|---|---|
| stories260K | `karpathy/tinyllamas` | `0bd21da7698eaf29a0d7de3992de8a46ef624add` | `stories260K/stories260K.bin`, `stories260K/tok512.bin` | MIT |
| SmolLM2-135M | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `config.json`, `model.safetensors`, `tokenizer.json` | Apache-2.0 |
| SmolLM2-360M | `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | `config.json`, `model.safetensors`, `tokenizer.json` | Apache-2.0 |
| SmolLM2-1.7B | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` | `config.json`, `model.safetensors`, `tokenizer.json` | Apache-2.0 |
| BitNet b1.58 2B4T | `microsoft/bitnet-b1.58-2B-4T` | `04c3b9ad9361b824064a1f25ea60a8be9599b127` | `config.json`, `model.safetensors` (the packed checkpoint), `tokenizer.json` | MIT |

Each licence is the one the model card states. Download a file from
`https://huggingface.co/<repository>/resolve/<revision>/<file>`. Put each
model in a directory of its own under `models/` at the root of the
repository, named as in the first column (`models/stories260K`,
`models/SmolLM2-135M`, `models/bitnet-b1.58-2B-4T`): the commands take that
directory, as a path from where they are run, and the commands on this page
are run from the root. Git ignores `models/`, and `reference/`, where the
reference data goes. Then check the files against these sums with
`sha256sum -c` in each model's directory:

```text
# stories260K
b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696  stories260K.bin
037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312  tok512.bin
# SmolLM2-135M
1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843  config.json
80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1  model.safetensors
9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c  tokenizer.json
# SmolLM2-360M
34f7801487078de7e434e19162c497e5cc6ff397080e40e8586627cb68a5168a  config.json
7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f  model.safetensors
9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c  tokenizer.json
# SmolLM2-1.7B
33397f6af8090f7290f27ce6fb1cd23a95fd0915a5c648dfd10b6002aaf7fc48  config.json
1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0  model.safetensors
9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c  tokenizer.json
# BitNet b1.58 2B4T
2b43e80788972e6d53967b01ac3609d7df23cf0aabb0c866e51be694a59c1149  config.json
8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b  model.safetensors
e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7  tokenizer.json
```

## Reference data

The commands that compare a pass with the model's own implementation read
reference data. The repository does not hold that data, but it holds the
programs that make it, in [`scripts/reference`](../scripts/reference).
Those programs call the upstream code. `scripts/reference` is the only
place in the repository that runs or restates upstream code: to make a
reference, the code must be the reference's own.

| reference | made by | read by |
|---|---|---|
| `ours.lgts`, `reference.lgts` (stories260K) | `dump_logits` around llama2.c's `run.c` | `llama2c compare` |
| `reference/SmolLM2-135M`, `-360M`, `-1.7B` | `reference_logits.py --double` | `llama compare`, `llama widths --reference`, `llama generate --case` |
| `reference/bitnet-b1.58-2B-4T-binary64` | `reference_logits.py --double --keep-type --hidden` | `bitnet compare`, `bitnet classifier`, `bitnet token --case`, `bitnet generate --case` |

Every other command needs the model's files alone, `llama2c staged` and the
`window` commands included. `--case` takes a prompt from a reference case;
`--ids` or `--prompt` gives one without it.

### stories260K: llama2.c

[`dump_logits.c`](../scripts/reference/dump_logits.c) includes llama2.c's
`run.c` unchanged. It runs the reference's own forward pass greedily, as
`run -t 0.0` does, and writes every position's logits to a file that starts
with `LGTS`. [`encode_texts.c`](../scripts/reference/encode_texts.c)
encodes lines with the reference's own tokenizer. Both are built against
`karpathy/llama2.c` at `350e04fe35433e6d2941dce5a1f53308f87058eb` (MIT), with
gcc for x86-64 at its baseline, which has no fused multiply-add. The
checkout goes under `models/` too, and the programs into `target/`:

```sh
git clone https://github.com/karpathy/llama2.c models/llama2.c
git -C models/llama2.c checkout 350e04fe35433e6d2941dce5a1f53308f87058eb
mkdir -p target
cc -O3 -I models/llama2.c -o target/dump_logits scripts/reference/dump_logits.c -lm
target/dump_logits models/stories260K/stories260K.bin models/stories260K/tok512.bin 256 "" reference.lgts
cargo run --release -p lambda-emulate -- llama2c generate \
    models/stories260K/stories260K.bin models/stories260K/tok512.bin --steps 256 --logits ours.lgts
cargo run --release -p lambda-emulate -- llama2c compare reference.lgts ours.lgts
```

### SmolLM2 and BitNet: transformers

[`reference_logits.py`](../scripts/reference/reference_logits.py) loads a
model's directory with PyTorch and Hugging Face's `transformers`, from local
files only and with no remote code. For every prompt of
[`prompts.txt`](../scripts/reference/prompts.txt) it writes a `case-KK`
directory, holding:

- the prompt and its ids;
- 16 tokens chosen greedily;
- the scores at every position of the prompt and before every token, in
  float32 and, with `--double`, in float64;
- with `--hidden`, the stream after every layer.

The top of the script describes each file. The references were made with
Python 3.12, `torch` 2.15.0 (CPU), `transformers` 5.27.1, `safetensors`
0.8.0 and `numpy` 2.5.5, plus `accelerate` 1.16.0, which the BitNet loader
needs:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -I scripts/reference/reference_logits.py \
    models/SmolLM2-135M scripts/reference/prompts.txt reference/SmolLM2-135M --steps 16 --double
TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -I \
    scripts/reference/reference_logits.py models/bitnet-b1.58-2B-4T scripts/reference/prompts.txt \
    reference/bitnet-b1.58-2B-4T-binary64 --steps 16 --double --keep-type --hidden
```

`TORCHDYNAMO_DISABLE=1` runs BitNet's compiled layers as plain Python, so
no C++ compiler is needed. BitNet's reference keeps three things in
float32 whatever type the model is widened to:

- its normalisation;
- its rounding of activations;
- its rotary table.

`--keep-type` states those three formulas in the type of their input, so
that `--double` is binary64 throughout. The float32 scores come out byte
for byte the same with it as without it. The BitNet reference needs about
23 GB of memory.
