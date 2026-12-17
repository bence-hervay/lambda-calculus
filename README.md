# lambda-calculus

**The pure untyped lambda calculus in Rust, and real language models run as lambda terms.**

**[▶ Watch the full demo on YouTube](https://youtu.be/t157vcy1nFY)**: stories260K writing its story as one lambda term, in a 4:20 film drawn from the reductions themselves.

Parse, convert, reduce and draw terms; build large ones from typed, tested
components; run released language models as beta-reduction, with any step
recoverable as an actual term. Terms are written in binary lambda calculus
(BLC), John Tromp's encoding of a term as bits, and drawn as his lambda
diagrams: a horizontal line for each abstraction, a vertical line from it
for each use of its variable, and a link for each application.

[![Eight library components on their cards, with the term of a whole language model rising behind them](docs/images/film-components.png)](https://youtu.be/t157vcy1nFY)
<sub>From [the project's film](https://youtu.be/t157vcy1nFY): eight components of the library, each a term reduced on its card, and behind them the term of stories260K about to write a story. Every picture is the [Tromp diagram](https://tromp.github.io/cl/diagrams.html) of a real state of a real reduction.</sub>

## Language models writing English as terms

| model | prompt → **continuation** | beta-reductions | size in BLC |
|---|---|---:|---:|
| [stories260K](https://huggingface.co/karpathy/tinyllamas) | *Once upon a time,* **there was a little boy named Timmy. Timmy loved to play with his toys and run around in the sun. One day, Timmy's mom saw** | 2,489,185,720, every one reduced | 37,852,387 bits of weights; 707,899,752 for the whole program |
| [BitNet b1.58 2B](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) | *Lambda calculus is one of the most* **fundamental formal systems in computer science, and it is used to model computation and programming languages. It is a formal system that uses lambda expressions to represent functions and variables.** | ≈ 3.8·10¹², projected | 1.39·10¹¹ bits of weights and tables |

<sub>stories260K's row is the film's run: 40 tokens drawn at temperature 0.5
with seed 8, in a window of 64 positions that keeps 8.
`lambda-film run crates/film/storyboards/stories.film stories` makes it again
and prints both counts.</sub>

**stories260K** writes its story as one closed term: the model, its
tokenizer, the sampler, the generation loop and the page it writes on,
reduced from the first beta-step to the last.

**BitNet** is far too large for that. Two of its 40 positions were reduced in
full as terms, and the total is projected from them (±4%). Its tokens are its
native pass's in binary64, which a whole token as terms matches to the bit,
and the page they are written on is reduced as terms. Its size in BLC,
139,000,955,622 bits, is measured on the graph a row at a time.

![stories260K's term writing its story onto a page](docs/images/stories-run.png)
<sub>stories260K's whole program as one term, mid-reduction. The counters are the beta-reductions so far and the term's size in binary lambda calculus.</sub>

The page is a term too: a display whose normal form's diagram *is* the
picture, every pixel a small term whose texture has the density of its
shade.

![A display's diagram up close, and the same diagram from afar reading Once](docs/images/display-once.png)
<sub>The page after the model's first token: its Tromp diagram up close, every pixel a texture (left), and the same diagram from afar (right).</sub>

![BitNet b1.58 2B writing its continuation into a display, as terms](docs/images/bitnet-lambda-display.gif)
<sub>BitNet b1.58 2B continuing *Lambda calculus is one of the most*, each token appended to a 32 × 8 text display by the display's own term, which wraps by character as a terminal does.</sub>

## Where it stands

| | area | state |
|---|---|---|
| ✅ | **Terms** | one hash-consed store of de Bruijn nodes; named, de Bruijn, binary lambda calculus and graph formats |
| ✅ | **Reduction** | three engines, each checked against the one before: specification → stepper → call-by-need machine |
| ✅ | **Pictures** | Tromp diagrams of any size; frames, timelapses and films of whole reductions |
| ✅ | **Library** | binary, integer, fixed-point and IEEE float arithmetic; lists, matrices, tries; loops and a small imperative language; tokenizers; transformers; displays; Game of Life |
| ✅ | **stories260K** | the whole program as one term, reduced from start to end |
| ✅ | **SmolLM2** 135M · 360M · 1.7B | whole tokens as terms, checked against the native pass |
| ✅ | **BitNet b1.58 2B** | whole tokens as terms, identical to the native pass to the bit |
| ✅ | **Film** | [a 4:20 film](https://youtu.be/t157vcy1nFY) of stories260K writing its story, drawn from the reductions themselves |

## Terms and their pictures

![Church addition of 3 and 5 reducing, one beta-step at a time](docs/images/church-add.gif)
<sub>`3 + 5` on Church numerals in six beta-steps, from the film: in every step the argument, in blue, is copied to each occurrence of its variable, in red.</sub>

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

Pictures are measured on the graph before anything is drawn, so a term far
too large to write out as a tree still draws into a 1920 × 1080 frame in
seconds.

| | |
|---|---|
| ![Binary addition as a Tromp diagram, cut into bands](docs/images/binary-add.png) | ![A Game of Life glider, four generations, as the machine reduces it](docs/images/life-run.gif) |
| `binary_add` from the library, wrapped into bands like lines of text | a Game of Life glider, four generations in 24,020 beta-steps |

```sh
printf '.O...\n..O..\nOOO..\n.....\n.....\n' > glider.txt
cargo run --release -p lambda-library --example life -- --small --generations 4 --term glider.txt > run.blc
lambda frames --engine machine --shared-form --frames 72 --frame 640x200 --same-size \
    --fuel unlimited --from blc --file run.blc --directory frames
# a film, from a storyboard
cargo run --release -p lambda-film -- render crates/film/storyboards/church-add.film add.mp4
```

## The component library

Every component is a closed lambda term with a type, defined in a `.lam`
file, tested against a native twin, and held to a **cost law** (adding two
`k`-bit binary numbers is linear in `k`; Church addition is linear in the
value).

| | |
|---|---|
| ![The softmax card: softmax of 0 and ln 3 reduced to its normal form](docs/images/softmax-card.png) | ![A small transformer that reverses its input, as one closed lambda term](docs/images/reversal-model.png) |
| softmax of `[0, ln 3]` in 8-bit floats, reduced to `[0.25, 0.75]` | a transformer that reverses its input, weights and all, as one closed term |

| family | holds |
|---|---|
| `logic` · `recursion` | booleans, comparisons, fixed points |
| `natural` · `integer` | Church and binary numerals, signed integers, accumulators for sums of products |
| `fraction` · `float` | fixed point; IEEE 754 binary16, bfloat16, binary32, binary64 bit for bit, with exp, softmax, attention; an 8-bit format small enough to watch them reduce |
| `data` · `composite` | pairs, lists, vectors and matrices typed by shape, tries, matrices held in a chosen form of product; programs that use several families at once |
| `control` | loops (lazy and strict), an imperative language compiled to one term, machines, a random generator, the generation loop |
| `text` | byte-level BPE tokenizers as terms, checked against Hugging Face's |
| `model` | transformers as one term: hand-weighted models; Llama and BitNet, each a step over a log of positions, run in a rolling window |
| `display` | pictures that are terms, seen in their own diagrams: binary pixels or shades, text in a bitmap font, and the display a model writes on |
| `automaton` | Conway's Game of Life, as the fastest and as the smallest term found |

What everything costs is pinned in tables the tests regenerate:
[machine costs](crates/library/src/cost/table.md) ·
[closed forms](crates/library/src/cost/law/closed_forms.md) ·
[a transformer's parts](crates/library/src/components/model/transformer/parts.md) ·
[programs](crates/library/src/components/control/costs.md) ·
[a display's writing](crates/library/src/components/display/interleaved/costs.md).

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
<sub>A whole forward pass of stories260K choosing its first token, as one term reduced by the machine: 46.2 million beta-steps, each frame stretched to fill the picture.</sub>

| model | native pass | one token as terms |
|---|---|---|
| stories260K (llama2.c) | bit for bit with the reference C | 4.6·10⁷ beta-steps |
| SmolLM2-135M | matches the reference's scores | 1.7·10¹⁰ beta-steps |
| SmolLM2-360M | float and integer passes choose the same tokens | 3.9·10¹⁰ beta-steps |
| SmolLM2-1.7B | float and integer passes choose the same tokens | 1.6·10¹¹ beta-steps |
| BitNet b1.58 2B | binary64 within 2·10⁻¹³ of the reference | 6.8·10¹⁰ beta-steps |

<sub>stories260K's count is from 17 December 2026, the others from 13 December, before later definitions made the components cheaper.</sub>

```sh
# stories260K as one program, choosing the greatest score at every token
cargo run --release -p lambda-emulate -- llama2c staged models/stories260K/stories260K.bin models/stories260K/tok512.bin \
    --prompt 'Once upon a time,' --tokens 56 --window 64,8 --write-program stories260K.blc
# one term reads the prompt and writes its continuation: about 2 minutes and 5 GB
printf 'Once upon a time,' | lambda run --file stories260K.blc

# one whole token of BitNet as terms
cargo run --release -p lambda-emulate -- bitnet token models/bitnet-b1.58-2B-4T --ids 128000
```

The program writes *Once upon a time,* **there was a little girl named Lily.
She loved to play outside in the park. One day, she saw a big, red ball. She
wanted to play with it, but it was too high.**

Model files are downloaded separately: [docs/models.md](docs/models.md) says
which, from where, how to check them, and how the reference data was made.

## How it fits together

```mermaid
flowchart LR
    formats["text · de Bruijn · BLC"] <--> store[("TermStore<br/>hash-consed graph")]
    store --> engines["specification · stepper · machine"]
    store --> pictures["Tromp diagrams<br/>frames · films"]
    library["component library<br/>typed terms + native twins"] --> store
    models["released models<br/>llama2.c · SmolLM2 · BitNet"] --> library
    engines --> journal[("journal<br/>any step → a term")]
```

Every format converts through the store, never directly to another. Whatever
an engine is doing, its state reads back as a real lambda term.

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
| [`lambda-bench`](crates/bench) | throughput of reduction, store, diagrams and models |

Each depends only on those above it. `cargo doc --workspace --no-deps --open`
builds the reference.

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

## Working on it

```sh
./scripts/check.sh      # format, lints, tests; run before every commit
```

Building needs a stable Rust at least as new as the `rust-version` in
[Cargo.toml](Cargo.toml), and compiling the tests about 4 GB of memory a
job; films need `ffmpeg`. The scripts that compare with Tromp's own
programs also need a C compiler, GHC and `taskset`.
The principles, the layout and the working agreements are in
[AGENTS.md](AGENTS.md).

## Licence

MIT; see [LICENSE](LICENSE). The third-party data under
[`corpus/external`](corpus/external) keeps its own licence, beside each part:
the strong-reduction tests (MIT), the Unicode Character Database (Unicode
License V3) and the unscii font (public domain).
