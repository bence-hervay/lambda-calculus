# lambda-library

Typed, reusable components: closed lambda terms, each with a name, a type
and a native twin that says what it computes, from booleans and numerals
to IEEE floats, tokenizers, displays and whole transformers. It builds on
`lambda-term`, `lambda-syntax`, `lambda-reduce`, `lambda-diagram` and
`lambda-corpus`; `lambda-emulate`, `lambda-film`, `lambda-cli` and
`lambda-bench` build on it.

| | |
|---|---|
| ![binary_add as a Tromp diagram, cut into bands](../../docs/images/binary-add.png) | ![A small transformer that reverses its input, as one closed lambda term](../../docs/images/reversal-model.png) |
| `binary_add`, which the first example applies, in bands like lines of text | a transformer that reverses its input, weights and all, as one closed term |
| ![A λ written into a display of 12 × 12 pixels, as one lambda term](../../docs/images/display-lambda.png) | ![float_to_bits as a Tromp diagram, cut into bands](../../docs/images/float-to-bits.png) |
| a λ written into a display of 12 × 12 pixels a pixel at a time: the display is one term, a row a band | `float_to_bits`: an IEEE 754 float of any format to its bit pattern |

## Examples

A component is applied as a term and natively at once; the machine reduces
the term and its normal form decodes to what the native twin says.

```rust
use lambda_library::{Natural, StandardLibrary};
use lambda_reduce::Fuel;

// Every component of every family, loaded into one library.
let StandardLibrary { mut library, components } = StandardLibrary::new();

// binary_add takes two binary numerals, lists of bits.
let add = components.natural.binary.add();
let store = library.store_mut();
let sum = add.apply_to(19, store).apply_to(23, store);

// The native twin's answer, computed beside the term ...
assert_eq!(sum.reference(), Ok(&Natural::from(42)));
// ... and the term's, reduced on the machine: its normal form lists the
// bits of 42, lowest first, the second binder of each a zero, the third a one.
let normal_form = library.normalize(sum.term().term(), Fuel::steps(10_000)).unwrap();
assert_eq!(
    lambda_syntax::named::print(library.store(), normal_form.term),
    "λa b c. b (λd e f. f (λg h i. h (λj k l. l (λm n o. n (λp q r. r (λs t u. s))))))"
);
assert_eq!(library.evaluate(sum.term(), Fuel::steps(10_000)), Ok(Natural::from(42)));
```

What the library is for: terms that compute bit for bit what a native
type does. Here `float_add` in binary32 is reduced and set beside Rust's
`f32`, where it rounds, overflows and cancels:

```rust
use lambda_library::{Floating, StandardLibrary};
use lambda_reduce::Fuel;

let StandardLibrary { mut library, components } = StandardLibrary::new();
// float_add takes its format first: binary32, 24 bits of significand
// and 8 of exponent.
let float32 = components.float.formats.float32();
let add = components.float.arithmetic.add::<24, 8>().apply(&float32, library.store_mut());

// x, y and x + y in binary32: rounded back, rounded, overflowed, cancelled.
let cases = [
    (1e8, 1.0, 1e8),
    (0.1, 0.2, 0.3),
    (f32::MAX, f32::MAX, f32::INFINITY),
    (1e-45, -1e-45, 0.0),
];
for (x, y, sum) in cases {
    let store = library.store_mut();
    let (left, right) = (Floating::from_f32(x), Floating::from_f32(y));
    let term = add.apply_to(left, store).apply_to(right, store);
    let reduced = library.evaluate(term.term(), Fuel::steps(1_000_000)).unwrap().to_f32();
    assert_eq!(reduced.to_bits(), sum.to_bits());
    assert_eq!(reduced.to_bits(), (x + y).to_bits());
}
```

The `lambda` command writes any component by its name, and
`lambda library draw` draws it:

```console
$ lambda library show church_add
λa b c d. a c (b c d)
```

## What is inside

| path | what it holds |
|---|---|
| [`src/lib.rs`](src/lib.rs) | the crate's documentation and its exports |
| [`src/typed/`](src/typed) | markers such as `Binary`, and `Typed<T>`, a term that carries one |
| [`src/number/`](src/number) | `Natural`, `Integer` and the float formats: the native values numerals stand for |
| [`src/encoding/`](src/encoding) | values written as terms and read back |
| [`src/library/`](src/library) | `Library`: a store, named definitions, definition files, evaluation, linking |
| [`src/reference/`](src/reference) | `Specified`: a term paired with the native value it must agree with |
| [`src/components/`](src/components) | the components, a directory per family and in it one per group (below) |
| [`src/cost/`](src/cost) | what an evaluation costs, laws of growth, Church numerals against binary |
| [`src/catalogue/`](src/catalogue) | every component with its type and its size, spliced and linked |
| [`src/evaluation/`](src/evaluation) | staged runs: each application native, reduced, compared or descended into |
| [`src/error.rs`](src/error.rs) | the union of the errors of every stage |
| [`src/testing.rs`](src/testing.rs) | helpers shared by the crate's tests |
| [`examples/`](examples) | the catalogue, the cost tables, where binary numerals overtake Church numerals, a model as one term, Life, displays, the Unicode tables |

The families, in the order they build on each other:

| family | what it holds |
|---|---|
| [`logic`](src/components/logic) | truth values and the outcomes of comparisons |
| [`recursion`](src/components/recursion) | the fixed-point combinator |
| [`natural`](src/components/natural) | natural numbers as Church, unary and binary numerals |
| [`data`](src/components/data) | pairs, optional values, tuples, lists, vectors, matrices and tries |
| [`composite`](src/components/composite) | programs that use several families at once |
| [`integer`](src/components/integer) | integers in sign and magnitude, and accumulators for sums of products |
| [`fraction`](src/components/fraction) | fixed-point numbers |
| [`float`](src/components/float) | IEEE 754 binary floating point, bit for bit, up to a Llama layer's pieces |
| [`control`](src/components/control) | loops lazy and strict, an imperative language, machines, random draws, the generation loop |
| [`model`](src/components/model) | transformers as one term, from hand-weighted ones to Llama and `BitNet` |
| [`text`](src/components/text) | byte-level BPE tokenizers and their pre-tokenizer, UTF-8, bytes as binary lambda calculus writes them |
| [`automaton`](src/components/automaton) | the Game of Life |
| [`display`](src/components/display) | pictures that are terms, seen in their own diagrams |

## See also

- `cargo doc -p lambda-library --open`: the reference, a page a family and a group.
- What the components cost: [machine costs](src/cost/table.md),
  [normal order](src/cost/normal_order.md),
  [closed forms of the laws](src/cost/law/closed_forms.md),
  [a transformer's parts](src/components/model/transformer/parts.md),
  [programs](src/components/control/costs.md),
  [a Llama step with its cache](src/components/model/llama/recompute.md),
  [writing on a display](src/components/display/interleaved/costs.md).
- The [top-level README](../../README.md).
