# lambda-reduce

Beta-reduction, by three engines that implement the same relation, each
checked against the one before: the textbook `specification` on trees, the
`stepper` that takes one beta-step at a time on the store, and the
`machine`, a call-by-need abstract machine that computes full normal forms
with sharing. It builds on `lambda-term` and `lambda-syntax`; the
diagrams, the library, the models and the `lambda` command reduce through
it.

The stepper shows every term on the way:

```console
$ lambda reduce --engine stepper --trace '(λm n f x. m f (n f x)) (λf x. f x) (λf x. f x)'
0: (λa b c d. a c (b c d)) (λa b. a b) (λa b. a b)
   redex (λa b c d. a c (b c d)) (λa b. a b)
1: (λa b c. (λd e. d e) b (a b c)) (λa b. a b)
   redex (λa b c. (λd e. d e) b (a b c)) (λa b. a b)
2: λa b. (λc d. c d) a ((λc d. c d) a b)
   redex (λc d. c d) a
3: λa b. (λc. a c) ((λc d. c d) a b)
   redex (λc. a c) ((λc d. c d) a b)
4: λa b. a ((λc d. c d) a b)
   redex (λc d. c d) a
5: λa b. a ((λc. a c) b)
   redex (λc. a c) b
6: λa b. a (a b)
```

## Example

```rust
use lambda_reduce::specification::{self, SizeLimit};
use lambda_reduce::{Fuel, ReadBackLimit, Reducer, Stepper, Strategy, normalize};
use lambda_syntax::named;
use lambda_term::TermStore;

let mut store = TermStore::new();
let source = "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f (f x))";
let sum = named::parse(source, &mut store).unwrap();
let four = named::parse("λf x. f (f (f (f x)))", &mut store).unwrap();

// The textbook definition, on a tree: what "correct" means.
let tree = store.extract_tree(sum);
let textbook = specification::normalize(&tree, Fuel::DEFAULT, SizeLimit::nodes(1_000)).unwrap();
assert_eq!(textbook.tree, store.extract_tree(four));

// The stepper, on the store, in normal order: the same steps.
let mut stepper = Stepper::new(Strategy::NormalOrder);
let stepped = stepper.reduce(&mut store, sum, Fuel::DEFAULT).unwrap();
assert_eq!(stepped.finished(), Some(four));
assert_eq!(stepped.metrics.beta_steps, textbook.beta_steps);

// Out of fuel, a run hands back the term it reached.
let paused = stepper.reduce(&mut store, sum, Fuel::steps(1)).unwrap();
assert_eq!(named::print(&store, paused.term()), "(λa b c. (λd e. d (d e)) b (a b c)) (λa b. a (a b))");

// The machine: the same normal form, with sharing.
let machine = normalize(&mut store, sum, Fuel::DEFAULT, ReadBackLimit::DEFAULT).unwrap();
assert_eq!(machine.finished(), Some(four));
```

## What is inside

| path                  | holds |
|-----------------------|-------|
| `src/specification/`  | beta-reduction as a textbook states it, on `TermTree`, with a limit on size |
| `src/stepper/`        | one beta-step at a time on the store, by strategy, every intermediate term observable |
| `src/machine/`        | the call-by-need machine: code, heap, collection, read-back, sessions and the shared form |
| `src/reduction.rs`    | what every engine reports: the outcome of a run and its metrics, and the `Reducer` trait |
| `src/fuel.rs`         | `Fuel`, the limit on beta-steps after which a run pauses |
| `src/error.rs`        | what can stop a reduction short of its fuel |
| `tests/`              | the engines against each other and the corpus, at their limits, and campaigns on random terms and real programs |

## See also

- `cargo doc -p lambda-reduce --open`: the reference, with the machine's
  design.
- What the machine's work costs, pinned by the library's tests:
  [cost table](../library/src/cost/table.md) and
  [normal-order counts](../library/src/cost/normal_order.md).
- `lambda reduce --help` and `lambda measure --help`.
- [The workspace README](../../README.md).
