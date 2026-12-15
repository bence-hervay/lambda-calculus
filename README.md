# lambda-calculus

**The pure untyped lambda calculus in Rust, and a language model built as one real lambda term.**

Parse, convert, reduce and draw terms; build large ones from typed, tested
components; run released language models as beta-reduction, with any step
recoverable as an actual term.

![Binary addition from the component library as a Tromp diagram, cut into bands](docs/images/binary-add.png)
<sub>`binary_add` from the library as a [Tromp diagram](https://tromp.github.io/cl/diagrams.html), wrapped into bands like lines of text.</sub>

## Where it stands

| | area | state |
|---|---|---|
| ✅ | **Terms** | one hash-consed store of de Bruijn nodes; named, de Bruijn, binary lambda calculus and graph formats |
| ✅ | **Reduction** | three engines, each checked against the one before: specification → stepper → call-by-need machine |
| ✅ | **Pictures** | Tromp diagrams of any size, frames and timelapses of whole reductions |
| ✅ | **Library** | binary, integer, fixed-point and IEEE float arithmetic; lists, matrices, tries; loops and a small imperative language; tokenizers; transformers; Game of Life; displays |
| ✅ | **stories260K** | every component of a real model's forward pass reduced as a term, every step recoverable |
| ✅ | **SmolLM2-135M** | writes English as terms: *Once upon a time* → *, there was a little girl named Lily*, every application reduced and checked; about 1.7·10¹⁰ beta-steps and 10–14 minutes a token on one core |
| ✅ | **SmolLM2-360M** | a whole token as terms, every application but the embedding reduced and checked; 3.9·10¹⁰ beta-steps, 21 minutes and 7.2 GB on one core |
| ✅ | **SmolLM2-1.7B** | a whole token as terms, 1.4 million applications reduced and checked, the embedding native on recorded evidence; 1.6·10¹¹ beta-steps, 98 minutes and about 10 GB on one core |
| ✅ | **BitNet b1.58 2B** | a whole token as terms, every application but the embedding's lookup reduced and checked, the token and the final stream the float pass's to the bit; 6.8·10¹⁰ beta-steps, 92 minutes and 6.5 GB on one core; 250 tokens of English in a rolling window, every one the native pass's, and its text written into a display as terms |

## How it fits together

```mermaid
flowchart LR
    formats["text · de Bruijn · BLC"] <--> store[("TermStore<br/>hash-consed graph")]
    store --> engines["specification · stepper · machine"]
    store --> pictures["Tromp diagrams<br/>frames · timelapses"]
    library["component library<br/>typed terms + native twins"] --> store
    models["released models<br/>llama2.c · SmolLM2 · BitNet"] --> library
    engines --> journal[("journal<br/>any step → a term")]
```

Every format converts through the store, never directly to another. Whatever
an engine is doing, its state reads back as a real lambda term. The rules the
code follows are in [AGENTS.md](AGENTS.md).

## Quick start

```sh
cargo build --release -p lambda-cli        # the program is target/release/lambda
```

```console
$ lambda convert --to blc 'λf x. f (f x)'
0000011100111010

$ lambda reduce --library 'church_add (λf x. f (f x)) (λf x. f x)'
λa b. a (a (a b))

$ lambda reduce --engine stepper --trace '(λx. x x) ((λy. y) (λz. z))'
0: (λa. a a) ((λa. a) (λa. a))
   redex (λa. a a) ((λa. a) (λa. a))
1: (λa. a) (λa. a) ((λa. a) (λa. a))
   redex (λa. a) (λa. a)
2: (λa. a) ((λa. a) (λa. a))
   redex (λa. a) ((λa. a) (λa. a))
3: (λa. a) (λa. a)
   redex (λa. a) (λa. a)
4: λa. a

$ lambda diagram 'λf x. f (f x)'
▀█▀▀▀█▀▀▀▀▀
▀█▀▀▀█▀▀▀█▀
 █   █▀▀▀▀
 █▀▀▀▀
 ▀
```

| command | does |
|---|---|
| `convert` | between named, de Bruijn and binary lambda calculus |
| `reduce` | to normal form on any engine, with fuel, a read-back limit and metrics |
| `diagram` | PNG, BMP, PBM, PGM, SVG or the terminal; huge terms reduced into a frame, in bands |
| `frames` | a reduction as numbered frames at one scale, ready for a video |
| `measure` | sizes on the graph and on the tree, and what each engine pays |
| `library` | list, show and measure the components; their cost laws |
| `corpus` | check an engine against terms with known normal forms |
| `program` | the library's small imperative language, run natively and as one term |
| `tokens` | a vocabulary as a term: encode and decode text |
| `run` | a closed term applied to stdin as bytes, its normal form written out as bytes (the BLC convention) |

Every command has `--help` with an example. Exit status: `0` done · `1` input
refused · `2` bad command line · `3` stopped at a limit · `4` file error ·
`5` a self-check disagreed.

## Watching a reduction

![A Game of Life glider, four generations, as the machine reduces it](docs/images/life-run.gif)
<sub>Four generations of a glider on an 8 × 8 board, the machine's shared state over 24,020 beta-steps in 72 frames.</sub>

```sh
cargo run --release -p lambda-library --example life -- --small --generations 4 --term glider.txt > run.blc
lambda frames --engine machine --shared-form --frames 72 --frame 640x200 --same-size \
    --fuel unlimited --from blc --file run.blc --directory frames
```

Pictures are measured on the graph before anything is drawn, so a term far
too large to write out as a tree (billions of pixels wide) still draws into
a 1920 × 1080 frame in seconds. `--bands` wraps a wide picture, `--shared-form`
shows the machine's state with its sharing, and `--same-size` keeps one scale
for the whole run, every picture held at its bottom left corner, where the
root is.

## The component library

Every component is a closed lambda term with a type, defined in a `.lam`
file, tested against a native twin, and held to a **cost law** (adding two
`k`-bit binary numbers is linear in `k`; Church addition is linear in the
value).

| family | holds |
|---|---|
| `logic` · `recursion` | booleans, comparisons, fixed points |
| `natural` · `integer` | Church and binary numerals, signed integers, accumulators for sums of products |
| `fraction` · `float` | fixed point; IEEE 754 binary16, bfloat16, binary32, binary64 bit for bit, with exp, softmax, attention; an 8-bit format small enough to watch them reduce |
| `data` | pairs, lists, vectors and matrices typed by shape, tries, matrices held in a chosen form of product |
| `control` | loops (lazy and strict), an imperative language compiled to one term, machines, a random generator, the generation loop |
| `text` | byte-level BPE tokenizers as terms, checked against Hugging Face's |
| `model` | transformers as one term: hand-weighted models; Llama and BitNet, each a step over a log of positions, run in a rolling window |
| `automaton` | Conway's Game of Life, as the fastest and as the smallest term found |
| `display` | pictures that are terms, seen in their own diagrams: pixels binary or in even shades, written a pixel at a time; text in a bitmap font (unscii-8, or any `.hex` font); an interleaved display, a normal form whose whole diagram is the picture, each pixel a texture of its own density, which a model writes its text on; the Game of Life |

What everything costs is pinned in tables the tests regenerate:
[machine costs](crates/library/src/cost/table.md) ·
[closed forms](crates/library/src/cost/law/closed_forms.md) ·
[a transformer's parts](crates/library/src/components/model/transformer/parts.md) ·
[programs](crates/library/src/components/control/costs.md).

![A small transformer that reverses its input, as one closed lambda term](docs/images/reversal-model.png)
<sub>A transformer that reverses its input, weights and all, as one closed lambda term.</sub>

![A λ written into a display of 12 × 12 pixels, as one lambda term](docs/images/display-lambda.png)
<sub>A λ written into a display of 12 × 12 pixels a pixel at a time: the display is one term, drawn by `lambda diagram --bands=12`, a row a band.</sub>

![SmolLM2-135M's text written into a display in unscii-8, as one lambda term](docs/images/display-text.png)
<sub>SmolLM2-135M's continuation appended to a text display in unscii-8, a few bytes at a time, as terms; every square is a pixel's own diagram, averaged here to an eighth of a cell.</sub>

## Real models as reduction

`lambda-emulate` reads a released model's own files, runs it natively, and
then runs it as the library's terms, one component application at a time.

```mermaid
flowchart LR
    app["component application<br/>(a policy for each component)"]
    app --> reduce["reduce its term"]
    app --> native["compute natively"]
    app --> both["both, compared"]
    app --> descend["descend into its parts"]
    reduce & native & both & descend --> journal[("journal<br/>one entry an application")]
    journal --> term["the whole run as one term,<br/>at any beta-step"]
```

A component is computed natively only after its term has been reduced and
compared on the model's real inputs. Everything skipped stays recoverable:
any journal entry rebuilds as a term and reduces on its own.

![A whole forward pass of stories260K, written as one term and reduced](docs/images/whole-token.gif)

*A whole forward pass of stories260K, choosing its first token, written as
one term and reduced by the plain machine: 50.6 million beta-steps, each
frame stretched to fill the picture.*

| model | native pass | tokenizer | as terms |
|---|---|---|---|
| stories260K (llama2.c) | bit for bit with the reference C | ✅ | every application, with journal and replay |
| SmolLM2-135M | matches the reference's scores | ✅ as a term | eight tokens of English, every application checked; 2,000 tokens in a rolling window, the loop and sampling as terms |
| SmolLM2-360M | float and integer passes choose the same tokens | shared with 135M | a whole token, the embedding native on recorded evidence |
| SmolLM2-1.7B | float and integer passes choose the same tokens | shared with 135M | a whole token, the embedding native on recorded evidence |
| BitNet b1.58 2B | binary64 within 2·10⁻¹³ of the reference | ✅ as a term | a whole token, the embedding's lookup native on the Llama's evidence; 250 tokens in a rolling window, the choice a term every token; its text written into a display as terms |

![BitNet b1.58 2B writing its continuation into a display, as terms](docs/images/bitnet-display.gif)
<sub>BitNet b1.58 2B continuing *Once upon a time*: each token appended to a 32 × 8 text display by the display's own term, the page the native page at every token.</sub>

```sh
cargo run --release -p lambda-emulate --example staged -- stories260K.bin tok512.bin --tokens 2
cargo run --release -p lambda-emulate --example staged -- stories260K.bin tok512.bin --window 64,32 --tokens 64 --write-program stories260K-program.blc
printf 'Once upon a time' | lambda run --file stories260K-program.blc   # one term (model, tokenizer, loop) writes the prompt and its continuation
cargo run --release -p lambda-emulate --example llama -- compare SmolLM2-135M reference/SmolLM2-135M
cargo run --release -p lambda-emulate --example llama -- token SmolLM2-135M --configuration smollm2-135m --prompt 'Once upon a time' --generate 8 --young 524288
cargo run --release -p lambda-emulate --example bitnet -- compare bitnet-b1.58-2B-4T reference/bitnet-b1.58-2B-4T-binary64
cargo run --release -p lambda-emulate --example bitnet -- token bitnet-b1.58-2B-4T --ids 128000
```

Model files are downloaded separately and are not part of the repository.

## Speed

One core, results checked, beside John Tromp's `nf` (C) where it runs
(12 December 2026, Xeon Platinum 8581C):

| workload | beta-steps | time | M beta-steps/s | `nf` |
|---|---:|---:|---:|---:|
| loop/flip 1000000 | 4,111,129 | 30 ms | 139 | 27 ms |
| church/fibonacci 18 | 5,740,874 | 41 ms | 141 | 31 ms |
| scott/list-sum 400 | 128,652,540 | 743 ms | 173 | 958 ms |
| read-back/power-of-two 20 | 1,048,611 | 97 ms | 11 | 790 ms |
| model/dense 10 | 1,104,831 | 11 ms | 103 | |

```sh
cargo run --release -p lambda-bench -- --list     # the workloads
scripts/measure.sh results/                       # the full report, before/after and beside nf
```

## Crates

| crate | purpose |
|---|---|
| [`lambda-term`](crates/term) | the store, binders, tables, digests |
| [`lambda-syntax`](crates/syntax) | text formats, binary lambda calculus and graphs |
| [`lambda-corpus`](crates/corpus) | terms with known normal forms ([corpus](corpus/README.md)) |
| [`lambda-reduce`](crates/reduce) | specification, stepper, machine, sessions |
| [`lambda-diagram`](crates/diagram) | Tromp diagrams: layout, frames, export |
| [`lambda-library`](crates/library) | typed components, encodings, staged evaluation |
| [`lambda-emulate`](crates/emulate) | released models, run natively and as reduction |
| [`lambda-film`](crates/film) | films of reductions from a storyboard |
| [`lambda-cli`](crates/cli) | the `lambda` command |
| [`lambda-bench`](crates/bench) | throughput workloads and reports |

Each depends only on those above it. `cargo doc --workspace --no-deps --open`
builds the reference.

## Working on it

```sh
./scripts/check.sh      # format, lints, tests; run before every commit
```

The principles, the layout and the working agreements are in
[AGENTS.md](AGENTS.md).
