# lambda-term

The one representation of a lambda term that every other crate speaks: an
append-only, hash-consed store of de Bruijn nodes, in which equal terms have
equal handles. It depends on no other crate of the workspace; the formats of
`lambda-syntax`, the engines of `lambda-reduce`, the diagrams, the library
and everything above them build their terms here.

A term in the store is a graph, and the same term written out as a tree can
be exponentially larger. `lambda measure` shows both sizes, here of the
forward pass of a small transformer from the component library:

```console
$ lambda measure --library model_forward_with
tree nodes         17230070
graph nodes        4227
variables          4442184
height             206
free depth         0
normal form        no
named bytes        51913735
de bruijn 0 bytes  40871526
de bruijn 1 bytes  40882844
blc bits           49021252
blc bytes          6127657
diagram width      17768735
diagram height     413
diagram segments   23194597
```

## Example

```rust
use lambda_term::analysis::measure;
use lambda_term::{Index, TermStore, term_digest};

let mut store = TermStore::new();
// λx. x x, built twice, is one term: equal terms have equal handles.
let build = |store: &mut TermStore| {
    let x = store.var(Index::new(0));
    let body = store.app(x, x);
    store.abs(body)
};
let first = build(&mut store);
assert_eq!(build(&mut store), first);

// Forty doublings of a variable: 41 nodes in the store, and a tree of
// more than two trillion, measured on the graph in 41 visits.
let mut term = store.var(Index::new(0));
for _ in 0..40 {
    term = store.app(term, term);
}
let sizes = measure(&store, term);
assert_eq!(sizes.distinct_nodes, 41);
assert_eq!(sizes.tree_nodes, (1 << 41) - 1);

// A digest names a term by its structure, the same in every store.
let mut other = TermStore::new();
let copy = other.import(&store, term);
assert_eq!(term_digest(&other, copy), term_digest(&store, term));
```

## What is inside

| path                 | holds |
|----------------------|-------|
| `src/store/`         | `TermStore`, `TermId` and `Node`; importing between stores; the limit on nodes an operation may add |
| `src/binding.rs`     | `Index`, `Level` and `Depth`: the three ways of counting binders, as three types |
| `src/operations/`    | shifting free variables and instantiating a bound one: all that beta-reduction needs |
| `src/traversal/`     | bottom-up folds over a term that visit each distinct subterm once, without host recursion |
| `src/table/`         | `TermTable` and `TermSet`: facts about a store's terms, kept by handle without hashing |
| `src/analysis.rs`    | sizes of a term as a graph and as a tree, measured on the graph |
| `src/digest/`        | `TermDigest`: 128 bits that name a term the same in every store, run and machine |
| `src/tree.rs`        | `TermTree`, the textbook tree, for specifications, tests and small examples |
| `src/option/`        | the named choices (styles, strategies, formats) that tools offer by name |
| `src/random/`        | seeded xorshift and `SplitMix64`, for examples that must be the same everywhere |
| `src/memory/`        | what the process holds in memory, as Linux reports it, for the tools that print it |
| `src/testing/`       | terms for tests here and in the crates above, behind the `testing` feature |

## See also

- `cargo doc -p lambda-term --open`: the reference.
- [The workspace README](../../README.md) and the principles in
  [AGENTS.md](../../AGENTS.md), the first of which is this crate.
