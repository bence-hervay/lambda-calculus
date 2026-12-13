# lambda-calculus

A toolkit for the pure untyped lambda calculus, written in Rust: parse and
print terms, convert between formats, reduce them to normal form, measure what
that costs, draw them as Tromp diagrams, and build large terms out of reusable,
typed components. The long-term goal is to assemble something as large as a
tiny transformer as one real lambda term and still run it.

Every term lives in one representation, a hash-consed store of de Bruijn
nodes; every format converts to or from it, and whatever an engine is doing,
its state can be read back as an actual lambda term. The principles the code
is built on are in [AGENTS.md](AGENTS.md).

## The `lambda` command

```sh
cargo build --release -p lambda-cli      # the program is target/release/lambda
lambda --help                            # every subcommand has --help with an example
```

A term is given as an argument, in a file (`--file`) or on standard input, in
named notation, with de Bruijn indices, or in binary lambda calculus.

### Convert

```console
$ lambda convert --to blc 'λf x. f (f x)'
0000011100111010

$ lambda convert --from blc --to de-bruijn-1 0000011100111010
λ λ 2 (2 1)
```

The formats are `named`, `de-bruijn-0`, `de-bruijn-1`, `blc` (the characters
`0` and `1`) and `blc-bytes` (packed). `\` can be typed for `λ`. A term is
stored as a graph and its text can be exponentially larger, so output has a
size limit (`--text-limit`, `--bit-limit`) that is checked before anything is
written.

### Reduce

Three engines, each checked against the one before: the `specification` is the
textbook definition, the `stepper` contracts one redex at a time in the order
of a strategy and shows every intermediate term, and the `machine` is the fast
one, a call-by-need machine that shares the work on every argument and reads
its state back as a term, in two forms: the reduct, the state written out by
substitution, a term the start reduces to; and the shared form, in proportion
to the state, which keeps the machine's sharing as redexes and gives the
reduct once exactly those are contracted. Its collector can copy, when the
caller asks, only what was made since its last collection, so that data a
run has forced once and goes on holding is not copied again at every
collection.
A `Normalizer` keeps one machine
and the program of every term of a store from run to run; a `Session` keeps
terms too, its roots, entered or applied to each other and normalised one at
a time, each run sharing what the runs before it forced, at the beta-steps of
the chain of bindings it stands for, less one a binding; a run stopped at a
limit is resumed, or abandoned with what its evaluation found kept; it
compacts its store and its program to what its roots still reach, so that a
long run that holds few roots stays within a bound; and its state, a run
paused included, is one term in the shared form, the chain with each root
bound to what it has become, which reduces to the normal forms of its roots.
A term entered from another store costs what is new in it: the session
remembers what it copied from each of the last few stores, and compiles a
subterm once, so a row of weights spelled in an alphabet of values the
session holds costs one new node a weight, whichever stores the rows and
the values come from.

```console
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
```

Reduction need not end, so every run has fuel, a number of beta-steps. A run
that uses it up writes the term it had reached and exits with status 3:

```console
$ lambda reduce --fuel 50 '(λx. x x) (λx. x x)'
(λa. a a) (λa. a a)
note: out of fuel after 50 beta-steps: the reduction is not finished, and the term written is the one it had reached; --fuel sets the limit
```

The machine has a second limit, `--read-back`: the steps it may take reading
its normal form back as a term, counted apart from the beta-steps. A run that
uses it up also writes the term it had reached and exits with status 3.

`--library` lets a term use the names of the component library, `--metrics`
reports what the run cost on standard error (standard output stays exactly
the term, so it can be piped on), and `--json` writes one document with both:

```console
$ lambda reduce --library --to de-bruijn-0 'church_add (λf x. f (f x)) (λf x. f (f (f x)))'
λ λ 1 (1 (1 (1 (1 0))))
```

### Draw

A [Tromp diagram](https://tromp.github.io/cl/diagrams.html) draws an
abstraction as a horizontal line, a variable as a vertical line hanging from
its binder, and an application as a link between two variables.

```console
$ lambda diagram 'λf x. f (f x)'
▀█▀▀▀█▀▀▀▀▀
▀█▀▀▀█▀▀▀█▀
 █   █▀▀▀▀
 █▀▀▀▀
 ▀

$ lambda diagram --library --scale 4 -o add.png binary_add
$ lambda diagram --library --extent binary_multiply
width     479
height    73
segments  541
```

Pictures are one bit per pixel, lines one pixel thick. The formats are `png`,
`bmp`, `pbm` (raw) and `plain-pbm`, `svg`, and `blocks` and `ascii` for a
terminal; `--scale K` turns every pixel into a K × K square, `--style` chooses
between Tromp's two ways of drawing applications, and `--polarity` chooses
white lines on black (the default) or black on white. In a PBM file a `1` is a
black pixel, so `--polarity dark-on-light --format plain-pbm` writes the plane
with `1` on the lines and `0` on the background. The size of a diagram is
worked out on the stored graph before anything is drawn (`--extent`), and
checked against `--pixel-limit`, or `--segment-limit` for SVG.

A diagram too large to look at is drawn reduced: `--frame 1920x1080` fits it
into a frame of that size, in greys, as a PNG or a PGM file (`pgm`, raw, and
`plain-pgm`). A pixel of the frame is as light as the share of it that lines
cover, worked out exactly from the segments, never by sampling. `--stretch`
gives up the proportions to fill the frame, `--ratio 1/8` states the scale
instead of the frame, and `--rounding` says how a share becomes one of 256
greys: `visible`, the default, never lets a line vanish, and `nearest` rounds.
A diagram is far wider than it is tall, so `--bands` cuts it into bands
stacked like lines of text, as many as fill the frame at the largest scale
(`--bands=8` states the count, `--band-gap` the rows between them). The frame
is drawn by walking the term as a graph: a subterm that falls inside one pixel
column of the frame is summed up once however often it occurs, so the cost
follows the graph and the frame, not the tree, and the picture may be wider
than 2^32 pixels. `--extent` with a frame prints the frame, the scale and the
bands without drawing.

`frames` draws a reduction, one picture per step, numbered, optionally all on
one canvas so that they line up as an animation. It uses the stepper in normal
order unless told otherwise, so two frames in a row differ by one redex:

```console
$ lambda frames --directory frames --same-size --scale 8 '(λf x. f (f x)) (λf x. f (f x))'
directory   frames
format      png
frames      7
beta steps  6
outcome     finished
width       35
height      21
```

A long run is not drawn step by step. `--frames K` draws K frames spread
evenly over the run, the first and the last among them (the run is made twice,
once to count its beta-steps, unless `--total` states them), `--at 10,20,500`
draws the frames after the beta-steps listed, and `--every N` one after every
N beta-steps. With the machine, `--shared-form` draws the state with its
sharing, a term that reduces to the term the state stands for and can be far
smaller, built under `--node-limit`. With `--frame` and `--same-size` one scale
holds for the whole run, so the frames neither zoom nor jump:

```console
$ lambda frames --directory frames --frame 640x360 --same-size --frames 5 \
    --engine machine --shared-form --fuel unlimited '(λt. t t t t) (λf x. f (f x))'
directory   frames
format      png
frames      5
beta steps  65576
outcome     finished
width       640
height      360
scale       640/262147
```

### Measure

```console
$ lambda measure --library binary_add
tree nodes         4230
graph nodes        119
variables          1412
height             36
free depth         0
normal form        no
named bytes        9221
de bruijn 0 bytes  8804
de bruijn 1 bytes  8804
blc bits           11493
blc bytes          1437
diagram width      5647
diagram height     73
diagram segments   6254
```

With `--reduce` the term is also reduced on every engine and each run's counts
are reported.

### Library and corpus

```console
$ lambda library list | head -4
group       name                    type                                       tree nodes  graph nodes  blc bits
boolean     true                    Boolean                                             3            3         7
boolean     false                   Boolean                                             3            3         6
boolean     if                      Boolean → A → A → A                                 8            8        19

$ lambda library show church_add
λa b c d. a c (b c d)

$ lambda corpus run numerals recursion --engine stepper
suite      cases  passed  failed  unfinished
numerals      44      44       0           0
recursion     24      24       0           0
total         68      68       0           0
```

`library costs` measures arithmetic on Church and on binary numerals in
beta-steps, and `library laws` lists the laws those costs are held to by the
tests (`binary_add x x (2k bits)`: a polynomial of degree 1 in the pairs of
bits, with a leading coefficient of 17 to 27). `library show --linked` writes
a component with the definitions it uses bound once by a λ instead of copied
in, wherever that is smaller (the library counts the bits of the binary
encoding exactly on the graph, so a linked term is never longer than the
copied one): `binary_add` is 1,324 bytes that way and 9,222 copied in. `corpus run` checks an
engine against terms with known normal forms (289 written for this repository
and 1,197 taken from elsewhere; see [corpus/README.md](corpus/README.md)).

### Programs

The library has a small imperative language (variables that hold numbers,
arrays of them, assignment, `if`, `while`, blocks that can be left early). A
program runs natively, and compiles to one closed lambda term that reduces to
the store the program ends with:

```console
$ cat gcd.imp
variables a, b, t

while b != 0 {
    t := a % b
    a := b
    b := t
}

$ lambda program run gcd.imp a=1071 b=462
a  21
b  0
t  0

run natively
  step limit   10000000
  outcome      finished
  steps        13
  assignments  9
  tests        4
  leaves       0

run as a term
  assignment         strict
  fuel               10000000
  outcome            finished
  beta steps         2379
  instructions       5109
  thunks created     612
  thunks forced      317
  read back steps    92
  collections        0
  peak survivors     0
  peak heap objects  3621
```

`program run` refuses to answer if the two stores differ. `--numbers integer`
gives the variables signs, `--assignment lazy` leaves a value unevaluated
until it is read, and `--only native` or `--only term` runs one of the two.
`program print` writes a program back as the library writes programs, and
`program term` writes the compiled term (with `--applied a=1071 b=462`, the
term applied to its starting store: 1,863 nodes and 4,584 bits of binary
lambda calculus here) in any format, for the other commands to reduce,
measure or draw. A variable declared after `arrays` holds a growable array,
kept in a trie: `a[i]` reads an element, `a[i] := e` writes one, an element
never written is zero, and `a=[3,1,2]` gives one its start on the command
line. The library's own programs, a sieve of Eratosthenes among them, are in
[crates/library/src/components/control/imperative/programs](crates/library/src/components/control/imperative/programs),
and what each costs natively and as a term is in
[costs.md](crates/library/src/components/control/costs.md).

### Tokens

A vocabulary file lists a model's tokens, one a line. `lambda tokens` encodes
bytes as those tokens and decodes tokens back to bytes, natively by the
library's specification and as terms: the vocabulary made into a term of
tries, with `token_encode` or `token_decode` applied to it and reduced on the
machine.

```console
$ lambda tokens encode hello.vocabulary hello.text
258 111
$ lambda tokens decode hello.vocabulary hello.tokens
hello
```

`encode` and `decode` refuse to answer if the two runs differ, and take
`--only native` or `--only term` to carry out one of them. `check` encodes,
decodes back, and reports what the terms took. `term` writes the vocabulary
as a term, or applied with `--encode` or `--decode`, for the other commands.
The vocabulary's term is counted against `--nodes` before it is built. The
example vocabulary is in
[crates/library/src/components/text/token/examples](crates/library/src/components/text/token/examples).

### Exit status

| status | meaning |
|---|---|
| 0 | success |
| 1 | the input was refused: a malformed term, an unknown name, or a result over a limit |
| 2 | the command line was wrong |
| 3 | a reduction stopped before it finished |
| 4 | a file or stream could not be read or written |
| 5 | a self-test failed: a corpus case, a library measurement, or two runs that disagree |

## The crates

Each depends only on the ones above it.

| crate            | directory         | purpose                                             |
|------------------|-------------------|-----------------------------------------------------|
| `lambda-term`    | `crates/term`     | the store, binders, tables, digests, instantiation  |
| `lambda-syntax`  | `crates/syntax`   | text formats and binary lambda calculus             |
| `lambda-corpus`  | `crates/corpus`   | collections of terms with known normal forms        |
| `lambda-reduce`  | `crates/reduce`   | specification, stepper and machine                  |
| `lambda-diagram` | `crates/diagram`  | Tromp diagrams: layout, bitmap, export              |
| `lambda-library` | `crates/library`  | typed reusable components and their encodings       |
| `lambda-emulate` | `crates/emulate`  | released models from their files, run as reduction  |
| `lambda-cli`     | `crates/cli`      | the `lambda` command                                |
| `lambda-bench`   | `crates/bench`    | throughput workloads and reports                    |

The crates are documented in their sources; `cargo doc --workspace --no-deps
--open` builds the reference.

The component library holds closed lambda terms with types, in families:

| family      | what it holds                                                              |
|-------------|----------------------------------------------------------------------------|
| `logic`     | booleans and three-way comparisons                                         |
| `recursion` | fixed points                                                               |
| `natural`   | Church numerals; unary numerals as data; binary numerals with add, subtract, multiply, divide, power, gcd, square root, shifts and bitwise operations, written and read as decimal digits |
| `integer`   | signed integers in sign and magnitude, with both divisions and rounding shifts; an accumulator in base four, two's complement, for sums of products: vectors prepared once, weights compiled by their value or, where the columns are long, added from a table of each entry's multiples; the top bits of a sum with the count and the sticky bit below them; and two computed numbers multiplied with one of them prepared once and the other read by its digits |
| `data`      | pairs, optionals, lists, tuples; vectors and matrices whose shapes are in their types, with dot product, argmax, transpose and matrix product over naturals, integers and fixed point; tries, tables keyed by binary numerals |
| `fraction`  | fixed-point numbers as scaled integers: multiply and divide with a rounded or floored rescale |
| `float`     | IEEE 754 binary floating point, bit for bit, in binary16, bfloat16, binary32 and binary64 from one definition: sums, differences, products, quotients, square roots and scalings by powers of two rounded to the nearest; comparisons, the total order, minimum and maximum; dot products and matrix-vector products in the order of a plain loop, the vector prepared once for every row, and with a matrix of bfloat16 read in its own bits; the exactly rounded dot product, its products summed on a long accumulator; the exponentials of binary32 and binary64 by stated table-driven algorithms, binary64's within a unit of the correctly rounded value; the pieces of a Llama layer (residual sum, RMS normalisation, rotary turn, softmax, SiLU and gated unit, a head of attention, the softmax and the head in binary32 and binary64) in the order of the float pass, and BitNet b1.58's (the squared rectifier and its gated unit, a vector's largest magnitude, the quantisation of a vector to integers of a stated width, the dequantisation of the integer sums of a ternary product), the choice of a token from float logits (the first greatest, or drawn by the integer models' sampler), each also a component of the evaluator; bit patterns; conversions from and to integers in the four rounding directions, to integral numbers, saturating to a width, and between any two formats; one NaN |
| `control`   | loops (while, bounded, repeat, over a range, over a list), each lazy or strict; statements with sequence, `if` and `while`; blocks that can be left early; stores of variables; a small imperative language over them with arrays, written as text, compiled to one term and checked against a native interpreter; a counter machine and a stack machine, as threaded code and as instruction lists; a seeded generator of uniform numbers (the minimal standard one, `std::minstd_rand`), held to the 10,000th number the C++ standard requires |
| `model`     | a transformer as one term: embedding through a trie, linear maps, rectifier, residual sums, unembedding by argmax; attention as a list of heads, each with its query, key, value and output matrices, under a hard or a normalised rule, masked causally or not; a model of any number of blocks whose weights are one value; generation of one token after another on a strict loop; four models with weights written by hand (reversal, indirection, period, and a sum of neighbours that needs two heads); a Llama in integers sized when its file is read: matrices quantised row by row, RMS normalisation, rotary positions, attention with grouped heads over a cache of every position's keys and values, the gated unit, each a term on lists of any length and a component at one of four levels (scalar, row, vector, head) |
| `text`      | byte strings into the tokens of a model's vocabulary and back: a vocabulary made into a term of tries, counted against a limit on nodes before it is built; encoding by a start as bytes, as characters with byte fallback, or as the bytes it knows with the others left out, and merges by rank in a balanced tree, n log n, by any split or by a listed order as Hugging Face's BPE does; checked against a native specification that encodes as llama2.c and tiktoken do; text cut by Digits, GPT-2's pattern and special tokens, and a released byte-level BPE tokenizer put together from its parts, checked token for token against Hugging Face's `tokenizers` on SmolLM2's vocabulary |
| `automaton` | Conway's Game of Life on a square board of any side, the cells outside it dead: one generation and many on a strict loop, as the fastest term found and as the smallest |

Each component is defined in a `.lam` file next to a native reference it is
tested against, and its cost is stated as a law that the tests hold: adding
two binary numerals of `k` bits takes `11k + 17` beta-steps for an even `k`
(it walks two bits a step, and the carry is the function it calls next),
multiplying them about `4k²` on random numbers and `29k + 50` when the first
is `k` ones, a `while` loop 2 beta-steps a round over its body,
and the product of two `n × n` matrices `10n³ + 25n² + 28n + 26` beta-steps
besides its `n³` multiplications and additions. That is how the library shows
that binary arithmetic takes time in the length of a number where Church
arithmetic takes time in its value. A law names its unit, so memory is stated
the same way: a strict loop keeps 19 objects alive however long it runs, and
the lazy one a number that grows with its rounds. `lambda library laws` lists
them all, group by group, with the sharing pairs that pin the work the
machine still repeats.

Components form a hierarchy, and `lambda_library::evaluation` evaluates an
application of one by a policy of its own. A component is the name of a
definition, the kinds of its arguments and one native definition, written
against an evaluator of the components below it, so the native definition
is also the decomposition. The plain evaluator computes everything
natively. The staged one asks, for each application, whether to compute
it natively, reduce its term, do both and compare, or descend into the
native definition and stage every child the same way, and tells an
observer of each application. A component is known by its name and a
digest of its term, so what was learned about it by comparison belongs to
that term and to no later definition under the same name. The Llama's step
is one straight line of such applications, the same for every evaluator,
and drawing the next token from the scores it ends in is one more. The
digest is `lambda_term::term_digest`, a fixed function of the term alone,
so a record written by one run names the same component in the next.

The Llama keeps every position's keys and values, and a table in the
library sets a step with that cache beside the same position recomputed
from the whole text, part by part, at the sizes of stories260K and of
SmolLM2-135M: recomputing costs most of a cached step for every position
read, and no less memory at its peak.
The float family's pieces are components too, from a scalar operation
through a row and a vector to a head of attention, so a staged run can
descend from a head to its single products and sums. So are the
tokenizer's two directions: a vocabulary is built into one term once and
held without being read back, and encoding a piece of text or decoding
tokens is an application to it, staged like any other.

The model family is where the library was heading: a transformer, weights
included, is one closed lambda term from token ids to token ids.

```sh
cargo run -q -p lambda-library --example model_term -- reversal 3 1 2 0 > applied.blc
lambda reduce --from blc --file applied.blc --metrics    # the tokens 0 2 1 3, and what they cost
cargo run -q -p lambda-library --example model_term -- reversal > model.blc
lambda diagram --from blc --file model.blc --output model.png
```

The reversing model is some fifteen thousand nodes as a tree, about half of
them the arithmetic its matrix products share (`model_term` prints the exact
size). It has no softmax and no layer norm: attention selects with an
argmax, or with positive parts normalised by their sum, so that every number
is an exact fixed-point integer and the term agrees with a native forward
pass on every input. A layer of attention is a list of heads whose exact
outputs are summed and rounded once; one of the models with weights by hand,
which gives every position the sum of its two neighbours, cannot be done by
one hard head and is checked on all 256 inputs with two. Where the beta-steps
of a pass go is in
[parts.md](crates/library/src/components/model/transformer/parts.md): in a
block of width 8 with dense random 4-bit weights, nearly all are in its eight
matrix products. Those add up in an accumulator in base four, two's
complement, into which each entry of a vector is turned once into the
functions that add and subtract it; a weight then costs by the bits of what
it multiplies and not by the width of the sum.

Under a causal mask a model also generates: `model_generate_hard` runs it on
a window of its last tokens, appends the token it chooses and shifts, on a
strict loop. A third model with weights by hand copies the token two
positions back, so generating continues a sequence of period three:

```sh
cargo run -q -p lambda-library --example model_term -- generate period --steps 5 1 2 3 > generated.blc
lambda reduce --from blc --file generated.blc --metrics  # the window 2 3 1 2
```

Every step costs the same, and the objects alive stay bounded however many
steps it runs; the laws of the generation group state both.

The automaton family runs Conway's Game of Life on a board that is a list of
rows of bits. Its fastest term does no arithmetic: it makes the rows into
dominoes, two cells a node, the sum of a column of three cells is which of
four functions is running, each reads a domino of each of three rows a
round, and the domino that waits for the next column is passed on as the
four rows it could start, so a generation costs the same on every board of
a side and grows with its cells. Its smallest term lets every live cell of
a block drop one answer from a short list. Both evaluate each generation
before the next, so that a long run keeps about one board; the laws of the
life group state time and memory, and `lambda library list` the sizes. On
2026-12-13 the `life` example ran the fastest term on a random board of side
1024 for 100 generations, in 1,536,806,794 beta-steps, and the smallest on
one of side 512 for 64 generations, in 1,600,207,310; both boards came out
as the plain simulator's.

```sh
printf '.O...\n..O..\nOOO..\n.....\n.....\n' > glider.txt
cargo run -q -p lambda-library --example life -- --generations 4 glider.txt
cargo run -q -p lambda-library --example life -- --small --term glider.txt > step.blc
lambda frames --from blc --file step.blc --engine machine --directory frames
```

`lambda-emulate` is the way from a released model to that: it reads a
model's own files, runs it natively in a fixed order of operations, defines
it in integers, and reduces it as terms one component application at a
time, comparing each with the native pass. Today it reads llama2.c's checkpoints and tokenizers, and a Llama
released on Hugging Face (`config.json`, `model.safetensors` or the files
its index names, `tokenizer.json`) through strict JSON and safetensors
readers of its own that refuse whatever they do not know; it also reads
the configuration and the checkpoint of BitNet b1.58, whose weights are
−1, 0 and 1 packed four to a byte with one scale a matrix, in a layout
established against the model's published master weights and stated with
that evidence in the reader's documentation, and runs that model forward
in binary64 or binary32, each ternary product one exact integer sum: in
binary64 its scores meet those of the reference library run in binary64
throughout to the last bits at every position compared, and its binary32
is held against its binary64. That model's tokenizer converts as a Llama's
does: its way of cutting text is Llama 3's pattern, a token of the beginning
goes before every text, and its merges, which make one text in several ways,
are ranked by their places in the list, as the reference library ranks them;
natively and as one term it gives the reference's ids for the prompts
compared. Its `f32` pass of a Llama
gives the scores of the reference C program bit for bit when that is built
without reordering or fused multiply-adds, and its tokenizer, which is the
library's, gives the reference's ids. The model files are not part of this
repository:

```sh
cargo run --release -p lambda-emulate --example llama2c -- generate \
    stories260K.bin tok512.bin --steps 120 --prompt "Once upon a time"
cargo run --release -p lambda-emulate --example integer_sweep -- stories260K.bin --tokens 10000
cargo run --release -p lambda-emulate --example staged -- stories260K.bin tok512.bin --tokens 2
cargo run --release -p lambda-emulate --example staged -- stories260K.bin tok512.bin --pass float
cargo run --release -p lambda-emulate --example staged -- stories260K.bin tok512.bin \
    --policy native --journal check --chain-limit 50000000 --term-at 1000000
cargo run --release -p lambda-emulate --example huggingface -- inspect SmolLM2-135M --float
cargo run --release -p lambda-emulate --example huggingface -- encode SmolLM2-135M "Once upon a time"
cargo run --release -p lambda-emulate --example llama -- compare SmolLM2-135M reference/SmolLM2-135M
cargo run --release -p lambda-emulate --example llama -- widths SmolLM2-135M --prose prose.tsv
cargo run --release -p lambda-emulate --example llama -- project SmolLM2-135M --prose prose.tsv
cargo run --release -p lambda-emulate --example bitnet -- compare bitnet-b1.58-2B-4T \
    reference/bitnet-b1.58-2B-4T-binary64
```

The second measures how closely the integer definition follows the float
model, width by width. The sixth prints what a model's directory holds (its
shape, every tensor, the parameter count) and reads it into the float
model, the seventh builds the model's tokenizer into the library's
pipeline and prints the ids of a text, and the last runs the float pass
on the model, beside a binary64 control in the same order, and holds both
against a reference's scores at every step. Its `widths` mode feeds prose
to integer forms of the model at several widths of weights and
activations, and says how often each chooses the float pass's token, or
has it among its first five; a configuration belongs to the model it was
measured on, and the table of those measured, with the default a model
not measured starts from, is in the documentation of `QuantiseOptions`;
`project` runs a form as the library's
Llama, reduces a sample of its applications as terms, and projects the
beta-steps a token takes. The three before those run a model on the
library's evaluator, through one `Runner` for the whole run: the
integer definition as the library's Llama, or the float pass on the
library's binary32 components, every operation on a vector a component
application, the prompt encoded and every token decoded by the
library's tokenizer, and the integer pass's next token chosen by the
library's components (`--temperature`, `--seed`); each application is
computed natively, reduced as its term, both and compared, or descended
into, as a policy by component name says (`--policy`), every position's
scores are checked against the plain native pass (the float ones bit for
bit), and the ledger of every component is printed at the end. The
library's own transformers stage the same way, to the tokens the whole
term reduces to. The journal and the ledger observe the same run. The
journal holds an entry an application, in order and under the one it
was descended from: the component by its name and the digest of its
term, each argument as a value stored once, the result of an earlier
entry, a constant held by name, a row of one, a kept list by its name and
length or an entry of one, or any of these prepared by a definition of
the library, made once a step, so that it grows with the number of
applications and not with their terms, and for each application the run
reduced, whether each argument was entered for it alone or was a root
of the run's session held from before. The third of them rebuilds every
application from the journal and the model's files, those computed
natively included, reduces it alone and checks it reaches the recorded
result, then writes the whole run as one term, the program the run's
session ran with every root bound in order, checks that it takes what
the run took and one beta-step a binding, and gives the run's term at a
beta-step of the run. The journal keeps the run's inputs too, every call
it was made with and what each gave, and a run with another policy
replays them and checks it is the same run.

## Benchmarks

```sh
cargo run --release -p lambda-bench -- --list             # the workloads
cargo run --release -p lambda-bench -- --filter church    # measure some of them
```

`lambda-bench` runs fixed workloads on one core and reports, for each, the
time (shortest, median and spread), beta-steps and instructions per second,
the deterministic counts beside them, and page faults. Every workload checks
its result, so a change in what an engine does cannot pass as a change in
speed. Beta-steps per second compares one engine on one workload before and
after a change; across engines or workloads only the time on a fixed term
with a checked result means anything, because a machine step binds once and
shares where a stepper step copies. Run it on a machine that is doing nothing
else: the report says which repetitions were disturbed, and counts one as
quiet only if nothing else could have run beside it. Each run is made on a
new machine, as one normalisation is; `--machine-memory kept` keeps one
machine for all the runs of a workload, as a program that normalises term
after term does.

`scripts/measure.sh <directory>` is the whole measurement in one command: the
report, the same harness built against the engines of earlier commits
(`--before <commit>`) with a table of what changed, and the machine beside
John Tromp's `nf`, a normaliser in C that is not part of this repository
(`--nf <path>`), on the same terms with the normal forms compared.

Measured that way on 12 December 2026, on one processor of a rented machine
with nothing else running (Xeon Platinum 8581C, commit 89de72d):

| workload                  | beta-steps  |   time | million beta-steps/s | time of `nf` | machine / `nf` |
|---------------------------|------------:|-------:|---------------------:|-------------:|---------------:|
| loop/flip 1000000         |   4,111,129 |  30 ms |                  139 |        27 ms |           1.10 |
| church/fibonacci 18       |   5,740,874 |  41 ms |                  141 |        31 ms |           1.33 |
| church/factorial 8        |   6,548,165 |  52 ms |                  125 |      crashes |                |
| scott/fibonacci 23        |   2,504,823 |  19 ms |                  129 |        58 ms |           0.39 |
| scott/list-sum 400        | 128,652,540 | 743 ms |                  173 |       958 ms |           0.77 |
| read-back/power-of-two 20 |   1,048,611 |  97 ms |                   11 |       790 ms |           0.12 |
| model/reversal 40         |   1,215,566 |   9 ms |                  131 |              |                |
| model/generate 150        |   1,943,906 |  13 ms |                  153 |              |                |
| model/dense 10            |   1,104,831 |  11 ms |                  103 |              |                |

The `model` rows are the library's transformer: forty passes of the reversing
model, 150 steps of generation, and one pass of a block of width 10 with
dense random weights, which is the one that behaves like a trained model:
its arithmetic branches on bits nobody arranged, and it runs a quarter slower
for it.

Below 1 the machine is the faster of the two. `nf` is a combinator machine
and its steps are not beta-steps, so only the times compare; its time for
the last row is mostly printing. On Church numerals it is the faster one, by
1.1 to 1.3 times. Two runs of one program on that machine differ by up to a
tenth on some workloads, so a smaller difference than that is not a finding.

## Working on it

```sh
./scripts/check.sh                         # format, lints and tests; run before every commit
cargo test --workspace --all-features      # the tests alone
```

`scripts/cross-check-tromp.py` compares the command with John Tromp's own
tool, which is not part of this repository: on every component of the library
it checks that his binary encoding is decoded and encoded again unchanged, and
that the diagram is the same in both styles, pixel for pixel. The script says
how to build his tool.

Read [AGENTS.md](AGENTS.md) first: it records the principles (one canonical
representation, faithful at every step, types carry the meaning, no host
recursion over terms, three tiers of reduction, tests cover the failures,
measure then optimise) and the conventions every crate shares.
