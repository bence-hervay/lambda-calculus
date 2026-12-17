# Corpus

Test data shared by the crates: terms together with what reducing them must
lead to, the components of the standard library as terms, the character
classes tokenizers cut text by, and a font. The `lambda-corpus` crate embeds
everything here and reads it; the reduction engines are tested against it in
`crates/reduce/tests`.

| directory                         | contents                                                     |
|-----------------------------------|--------------------------------------------------------------|
| `reductions/`                     | hand-written terms with their expected normal forms          |
| `library/`                        | generated: the standard library's components up to 16 KiB, each with its type and linked term |
| `external/strong-reduction-tests` | 1,197 term / normal-form pairs from a third-party test suite |
| `external/unicode-16.0.0`         | general categories and `White_Space` of the Unicode Character Database 16.0.0 |
| `external/unicode-17.0.0`         | general categories of the Unicode Character Database 17.0.0  |
| `external/unscii-2.1`             | unscii-8, a font of 8 × 8 glyphs in the Public Domain        |

## Hand-written reductions

One file per topic, 289 cases in all. A case is a term and either its
beta-normal form or the statement that it has none.

| file              | cases | topic                                                                        |
|-------------------|------:|------------------------------------------------------------------------------|
| `combinators.txt` |    36 | S, K, I, B, C, W and the identities between them; the iota basis             |
| `booleans.txt`    |    31 | Church booleans: the truth tables, and what happens to unknowns              |
| `numerals.txt`    |    44 | Church numerals: successor, sum, product, power, predecessor, comparison     |
| `data.txt`        |    35 | pairs, lists and numbers in the Church and the Scott encoding                |
| `recursion.txt`   |    24 | fixed-point combinators: factorial, Fibonacci, Ackermann                     |
| `strategies.txt`  |    20 | terms that normalise only if a diverging part is left alone                  |
| `binders.txt`     |    35 | redexes under binders and inside arguments, open terms, eta-redexes that stay |
| `capture.txt`     |    28 | variable-capture traps: each fails under a classic shifting mistake          |
| `sharing.txt`     |    16 | duplicated work, and normal forms far larger than their terms                |
| `divergence.txt`  |    20 | terms without a normal form: loops, growth, divergence that cannot be dropped |

In the code, `lambda_corpus::SUITES` lists these suites, then the external
one; the topic column above is each suite's description, and a test holds
this table to the code.

Every case of `strategies.txt` is marked `beyond applicative-order`: it has a
normal form that applicative order fails to reach. A case that normal order
cannot finish in a reasonable number of steps, such as one of `sharing.txt`,
is marked `beyond normal-order`. `divergence.txt` promises more than its
cases say one by one: it is the only file with diverging terms. The tests
hold the files to all of this.

### The format

```text
-- Combinators and the identities between them.

let K = λx y. x
let S = λx y z. x z (y z)

case S K K is the identity
term S K K
normal λx. x

case K keeps its first argument
free a b
term K a b
normal a

case a long term may continue on indented lines
term S (K (S K K))
       (S K K)
normal λx. x

case omega has no normal form
term (λx. x x) (λx. x x)
diverges

case applicative order never gets past the argument
term (λx y. y) ((λx. x x) (λx. x x))
normal λy. y
beyond applicative-order
```

```text
file       := (definition | case)*           -- with at least one case
definition := "let" NAME "=" term
case       := "case" name
              ( "free" NAME+
              | "term" term
              | "normal" term
              | "diverges"
              | "beyond" STRATEGY )*         -- in any order
```

* The file is read line by line. A line that starts with a key (`let`,
  `case`, `free`, `term`, `normal`, `diverges`, `beyond`) in its first column
  begins an entry. An indented line continues the term of the `let`, `term` or `normal`
  entry above it. Blank lines are ignored everywhere.
* A comment runs from `--` to the end of the line and may stand on a line of
  its own or after anything else.
* A `term` is written in the named notation (`λx y. x`, or `\x y. x`;
  application associates to the left, an abstraction extends as far right as
  it can). Besides the variables it binds itself it may use the free
  variables its case declares and the names defined by the `let` entries
  above it. A variable hides a definition of the same name.
* `let` names a *closed* term for the rest of the file. A definition may use
  earlier definitions and cannot be replaced by a later one. It need not be
  normal.
* `case` begins a case. Everything up to the end of the line, or up to a
  comment, is its name, which must be unique in the file. The entries that
  follow, up to the next `case` or `let`, describe it:
  * `free` declares free variables, outermost first. At most one per case.
  * `term` is the term to reduce. Exactly one per case.
  * `normal` is the beta-normal form the term must have. It is compared up to
    the names of bound variables only; eta-conversion is not applied. It may
    use definitions, which is how a normal form too large to write out is
    stated (`sharing.txt`).
  * `diverges` states that the term has no normal form. A case has `normal`
    or `diverges`, never both and never neither.
  * `beyond` marks a case whose normal form a strategy does not reach, with
    the name of the strategy: `normal-order` (it would take more steps than a
    test can spend) or `applicative-order` (it never gets there). A case may
    have one of each, and only a case with `normal` may have any. The tests
    of the engines ask another strategy to confirm such a case.

The reader (`lambda_corpus::text::read`) reports the first problem with its
line and column and shows the line. Beyond the grammar it rejects a `normal`
term that contains a redex, a `diverges` case whose term is already normal,
and a mark on a `diverges` case.

### How the expectations were established

No expectation was taken from the output of the abstract machine.

* **By hand first.** Each normal form was written down from what the term
  means (the truth table of a connective, the value of an arithmetic
  expression, the defining equation of a combinator) or derived by
  reduction on paper; where the derivation is not immediate it is in a
  comment above the case. The long numerals (twenty-four and up) were typed
  by repeating `f (` the stated number of times.
* **Then against the definition.** Every case was run through
  `lambda_reduce::specification::normalize`, the textbook definition of
  reduction on trees, and the result compared with what had been written
  down. Three slips of the hand came to light this way and were corrected,
  with the derivation redone in the comment of the case: `pred (succ n)` for
  an unknown `n` and a forgotten pair of trailing arguments in `capture.txt`
  (both found by the specification), and an expected "normal form" that
  still contained a redex (found by the reader before anything ran). The
  specification confirmed every expected normal form but one: `forty
  duplications` in `sharing.txt` has a normal form of 2^41 - 1 abstractions,
  beyond the specification and beyond normal order altogether. Its
  expectation follows by induction from `ten duplications`, which the
  specification did confirm, and the applicative-order stepper reaches it in
  forty steps.
* **Divergence by argument.** A term without a normal form cannot be
  confirmed by running it. Each case of `divergence.txt` says in a comment
  why no reduction of it ends: it cycles through terms that have a single
  redex each, or its head reduction is infinite, or that is true of a
  subterm in a position nothing can discard.

`crates/reduce/tests/corpus_reductions.rs` repeats the comparison with the
specification and the steppers on every test run, within limits that leave
the eleven largest cases to the steppers alone, and then holds the machine
to the same expectations. Its ignored test
`the_specification_confirms_the_largest_cases_too` repeats the comparison in
full, which takes the specification about half a minute.

## The library's components

`library/linked-components.tsv` is generated, not written by hand. It has
a line for each component of the standard library, in the order `lambda
library list` gives them: the name, the type and the term `lambda library
show --linked` writes, separated by tabs. The reduction campaign of
`crates/reduce/tests` builds its programs from these components.

A component whose linked term is longer than 16 KiB
(`lambda_corpus::library::LARGEST_TERM`) is left out. Those are the whole
models and the float formats they compute in, a few hundred kilobytes
each, which would make the file eight times as large and are programs no
campaign runs to the end.

When the library changes, the test
`the_corpus_holds_every_component_linked_as_the_command_writes_it` of
`lambda-cli` fails and names the first line that differs. The file is
then written again by:

```sh
cargo build --release -p lambda-cli
L=target/release/lambda
$L library list | awk -F '  +' 'NR > 1 { print $2 "\t" $3 }' |
  while IFS="$(printf '\t')" read -r name type; do
    printf '%s\t%s\t%s\n' "$name" "$type" "$($L library show --linked "$name")"
  done | LC_ALL=C awk -F '\t' 'length($3) <= 16384' > corpus/library/linked-components.tsv
```

## External suites

`external/strong-reduction-tests` holds Marvin Borner's suite; see the
`README.md` there for its origin, licence and format. Its expectations are
the suite's own. `lambda_corpus::external::strong_reduction_tests::cases()`
streams the cases without decompressing the file as a whole.

## Unicode

`external/unicode-16.0.0` and `external/unicode-17.0.0` hold files of the
Unicode Character Database, unchanged, with their licence. The `README.md`
in each records where the files came from, their checksums, and which part
of which tokenizer the version is for. `lambda_corpus::external::unicode`
reads them; its tests check that every code point has exactly one general
category in each version and that the files agree with Rust's own tables
where those follow the same version.
