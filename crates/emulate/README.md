# lambda-emulate

Released language models, read from their own files and run as
lambda-calculus reduction. A model's weights become the components of
[`lambda-library`](../library), and a run applies them one by one, each
reduced by [`lambda-reduce`](../reduce), computed natively or both and
compared. The film crate, [`lambda-film`](../film), draws its runs.

![BitNet b1.58 2B writing its text on a display, as a lambda term](../../docs/images/bitnet-lambda-display.gif)

<sub>BitNet b1.58 2B continues a prompt on a page of a display. Its loop, the window and the page are reduced as terms.</sub>

## Example

The crate reads llama2.c's checkpoints and Hugging Face's directories
with readers of its own, and runs the model as released, in `f32`. Here a
model is built, written in llama2.c's format, and read back:

```rust
use lambda_emulate::llama2c::{StoredRotary, read_checkpoint, write_checkpoint};
use lambda_emulate::{Classifier, Constants, FloatForward, FloatMatrix, FloatModel, FloatWeights};
use lambda_emulate::{LayerWeights, Shape, Sizes, TokenId};

// Width two, one layer, three tokens, two positions, every matrix the identity.
let sizes = Sizes {
    width: 2, hidden: 2, layers: 1, heads: 1, key_value_heads: 1, vocabulary: 3, context: 2,
};
let identity = || FloatMatrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
let embedding = FloatMatrix::new(3, 2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
let layer = LayerWeights {
    attention_norm: vec![1.0; 2], query: identity(), key: identity(), value: identity(),
    output: identity(), feed_forward_norm: vec![1.0; 2], gate: identity(), up: identity(),
    down: identity(),
};
let (layers, final_norm, classifier) = (vec![layer], vec![1.0; 2], Classifier::Tied);
let weights = FloatWeights { embedding, layers, final_norm, classifier };
let model = FloatModel::new(Shape::new(sizes).unwrap(), Constants::LLAMA, weights).unwrap();

let rotary = StoredRotary::new(1, vec![1.0, 1.0_f32.cos()], vec![0.0, 1.0_f32.sin()]).unwrap();
let mut file = Vec::new();
write_checkpoint(&model, &rotary, &mut file).unwrap();
let read = read_checkpoint(&file).unwrap().model;
assert_eq!(read.weights(), model.weights());

// Token 0 is (1, 0), and every layer keeps the stream on that axis:
// tokens 0 and 2 score alike and token 1 nothing.
let logits = FloatForward::new(&read).step(TokenId::new(0)).unwrap().to_vec();
assert_eq!((logits[0] == logits[2], logits[1]), (true, 0.0));
```

The `lambda-emulate` program runs released models from their files, one
family of commands for each format:

```sh
cargo build --release -p lambda-emulate        # the program is target/release/lambda-emulate
```

[`docs/models.md`](../../docs/models.md) says where each model comes from,
and puts it under `models/` at the root of the repository, where these
commands are run. The outputs below were recorded with the models it
names, at the revisions it gives; no test runs them, since they need the
models, and their timings vary from machine to machine. llama2.c's
stories260K, on its own float pass, then staged in a rolling window:

```console
$ lambda-emulate llama2c generate models/stories260K/stories260K.bin models/stories260K/tok512.bin --prompt "Once upon a time" --steps 48
Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a big, red ball. She wanted to
$ lambda-emulate llama2c staged models/stories260K/stories260K.bin models/stories260K/tok512.bin --window 64,32 --tokens 24
Once upon a time, there was a little girl named Lily. She loved to play outside in the p

24 tokens in a window of 64 keeping 32, 0 rolls and 28 steps, in 0.1 s: 201.6 tokens a second; the native pass took 0.0 s.
The same tokens as the native pass, rolled the same way, in as many steps.
The journal: 105 entries, 269 arguments, 213 values in 542285 bytes, 19367 bytes a step.
```

SmolLM2 from its Hugging Face directory:

```console
$ lambda-emulate llama encode models/SmolLM2-135M "The capital of France is"
504 3575 282 4649 314
$ lambda-emulate llama generate models/SmolLM2-135M --ids 504,3575,282,4649,314 --tokens 8
read models/SmolLM2-135M in 516.22ms
 the capital of the country.


12 positions of the float pass in 1.4 s
```

BitNet b1.58 2B, its pass in binary64:

```console
$ lambda-emulate bitnet generate models/bitnet-b1.58-2B-4T --prompt "The capital of France is" --tokens 8
read models/bitnet-b1.58-2B-4T in 1.74s; 2.55 GB resident
<|begin_of_text|>The capital of France is Paris. Paris is a city that is
13 positions of the binary64 pass, 6 of them the prompt's, in 6.7 s, 0.516 s a position
$ lambda-emulate bitnet inspect nowhere; echo "exit $?"
lambda-emulate: nowhere/config.json: No such file or directory (os error 2)
exit 4
```

Every command's `--help` says which files it needs and gives an example.
A run that fails exits with the statuses of the `lambda` command: 1 for
refused input, 2 for a malformed command line, 4 for a file it could not
read or write, and 5 for a check that does not hold.

## What is inside

| path | holds |
|---|---|
| [`src/model`](src/model) | a Llama-style model: its shape, token ids, positions and `f32` weights |
| [`src/llama2c`](src/llama2c) | llama2.c's checkpoint and tokenizer files, and its way of tokenizing |
| [`src/huggingface`](src/huggingface) | a Llama's or a `BitNet`'s `config.json`, weights and `tokenizer.json` |
| [`src/json`](src/json) | a strict reader of JSON, for the files models are released with |
| [`src/safetensors`](src/safetensors) | tensors by name from a safetensors file, as views of its bytes |
| [`src/float`](src/float) | the forward pass in `f32`, one position at a time |
| [`src/bitnet`](src/bitnet) | `BitNet` b1.58's pass in binary64 and binary32, and its weights for the library |
| [`src/integer`](src/integer) | the model defined in integers, which is what the terms compute |
| [`src/agreement`](src/agreement) | how closely an integer model follows the float one, by teacher forcing |
| [`src/run`](src/run) | staged runs, their journal, runs in a rolling window, timelapses and pages |
| [`src/evidence`](src/evidence) | what a run showed of each component, and the policy made from it |
| [`src/sampling`](src/sampling) | choosing the next token, greedily or at a temperature |
| [`src/validation`](src/validation) | files of logits from a reference implementation, and comparing them |
| [`src/memory`](src/memory) | the process's resident memory, now and at its peak |
| [`src/error.rs`](src/error.rs) | the union of the errors of every stage |
| [`src/testing.rs`](src/testing.rs) | the small models and tokenizers the unit tests build |
| [`src/bin/lambda-emulate`](src/bin/lambda-emulate) | the program: one directory a family of commands, and the files, values and pages they share |
| [`examples`](examples) | one short run a format: a llama2.c model, a Llama from Hugging Face, `BitNet` |
| [`tests/binary.rs`](tests/binary.rs) | the program run on files the test writes: a command of each family, and its exit statuses |
| [`tests/window_journal.rs`](tests/window_journal.rs) | a run in a rolling window, rebuilt from its journal and reduced to its results |

## See also

* [`docs/models.md`](../../docs/models.md): the models, their revisions,
  licences and checksums, and how the reference data is made.
* `cargo doc -p lambda-emulate --open`: the reference, from a model's
  files to a run as terms.
* [`lambda-library`](../library): the components a model is made of, and
  their cost tables.
* The [top-level README](../../README.md).
