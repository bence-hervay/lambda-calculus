# lambda-corpus

Terms whose normal forms are known: the evidence every reduction engine is
checked against. It builds on [`lambda-term`](../term) and
[`lambda-syntax`](../syntax), and depends on no engine. The tests of
[`lambda-reduce`](../reduce) and the `lambda corpus` command read it.

The data itself lives at the top of the repository, in
[`corpus/`](../../corpus/README.md): hand-written suites, one file a topic,
and third-party suites under `corpus/external`, each with its licence. This
crate embeds all of it and reads it.

## Example

A suite yields its cases one at a time. A case is decoded into a store of
the caller's choosing, and its expectation is then a comparison of handles:

```rust
use lambda_corpus::{Expectation, Suite};
use lambda_syntax::named;
use lambda_term::TermStore;

let combinators = Suite::named("combinators").unwrap();
let case = combinators
    .cases()
    .map(Result::unwrap)
    .find(|case| case.name() == "S K K is the identity")
    .unwrap();

let mut store = TermStore::new();
let decoded = case.decode(&mut store).unwrap();
assert_eq!(named::print(&store, decoded.term), "(λa b c. a c (b c)) (λa b. a) (λa b. a)");
let Expectation::NormalForm(normal_form) = decoded.expectation else {
    panic!("the case has a normal form");
};
assert_eq!(named::print(&store, normal_form), "λa. a");
```

The same check, for every case of every suite, from the command line:

```console
$ lambda corpus run --engine machine
suite                   cases  passed  failed  unfinished
combinators                36      36       0           0
booleans                   31      31       0           0
numerals                   44      44       0           0
data                       35      35       0           0
recursion                  24      24       0           0
strategies                 20      20       0           0
binders                    35      35       0           0
capture                    28      28       0           0
sharing                    16      16       0           0
divergence                 20      20       0           0
strong-reduction-tests   1197    1197       0           0
total                    1486    1486       0           0
```

## What is inside

| path | holds |
|---|---|
| [`src/suite`](src/suite) | every suite, hand-written or external, under one type; `SUITES` lists them |
| [`src/case`](src/case) | a case, its expectation and its marks, and decoding it into a store |
| [`src/text`](src/text) | the line-oriented format the hand-written suites are written in |
| [`src/reductions.rs`](src/reductions.rs) | the hand-written suites of `corpus/reductions`, embedded |
| [`src/external`](src/external) | the third-party suite, the Unicode tables and the font of `corpus/external`, embedded and streamed |
| [`src/error.rs`](src/error.rs) | the error of reading a suite and decoding its cases in one go |
| [`tests/hostile_input.rs`](tests/hostile_input.rs) | malformed and adversarial input to every reader |

## See also

* [`corpus/README.md`](../../corpus/README.md): the suites, their topics and
  the format, with an example.
* `cargo doc -p lambda-corpus --open`: the reference.
* The [top-level README](../../README.md).
