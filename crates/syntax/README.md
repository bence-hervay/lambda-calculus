# lambda-syntax

Every way a lambda term is written down: named text, de Bruijn text, John
Tromp's binary lambda calculus, and the graph format that writes each
distinct subterm once. Each format reads into a `TermStore` of
`lambda-term` and writes out of it, never straight into another format.
The engines, the diagrams, the library and the `lambda` command read and
write their terms through it.

```console
$ lambda convert --to de-bruijn-0 'λf x. f (f x)'
λ λ 1 (1 0)

$ lambda convert --from blc --to named 0000011100111010
λa b. a (a b)
```

## Example

```rust
use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::{SyntaxErrorKind, TextLength, TextLimit, blc, named};
use lambda_term::TermStore;

let mut store = TermStore::new();
let two = named::parse("λf x. f (f x)", &mut store).unwrap();

// One term, three notations; every one reads back to the same handle.
assert_eq!(named::print(&store, two), "λa b. a (a b)");
assert_eq!(de_bruijn::print(&store, two, IndexBase::Zero), "λ λ 1 (1 0)");
assert_eq!(blc::encode(&store, two).to_text(), "0000011100111010");
assert_eq!(de_bruijn::parse("λ λ 1 (1 0)", &mut store, IndexBase::Zero), Ok(two));

// Malformed input is a value that says what is wrong and where: here
// the "(" five bytes in, for a λ takes two.
let error = named::parse("λx. (x x", &mut store).unwrap_err();
assert_eq!(error.kind, SyntaxErrorKind::UnclosedParenthesis);
assert_eq!((error.span.start, error.span.end), (5, 6));

// The size of a text is known from the graph before it is written, and a
// text over its limit is refused before anything is allocated for it.
let length = named::printed_length(&store, two, TextLimit::DEFAULT);
assert_eq!(length, TextLength::Exactly(14));
assert!(named::print_within(&store, two, TextLimit::bytes(13)).is_err());
```

## What is inside

| path               | holds |
|--------------------|-------|
| `src/text/`        | the named and the de Bruijn notation: lexer, parser, printer, files of entries and source positions |
| `src/blc/`         | binary lambda calculus: bits, encoding and decoding, and the byte streams programs read and write |
| `src/graph/`       | the graph format: every distinct subterm once, in bytes |
| `src/error.rs`     | the error of each stage, and one `Error` for code that runs several |
| `src/buffered.rs`  | writing many small pieces to a writer in few calls |
| `tests/`           | round trips, formats that agree, sizes known in advance, hostile input and terms nested past any stack |

## See also

- `cargo doc -p lambda-syntax --open`: the reference, with the table of
  each format's operations.
- `lambda convert --help`.
- [The workspace README](../../README.md).
