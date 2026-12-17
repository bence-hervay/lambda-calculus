# Working on this repository

A toolkit for the pure untyped lambda calculus: parse and print terms, convert
between formats, reduce them to normal form, draw them, and build large terms
out of reusable, typed components. Its aim is to run released language models
as real lambda terms, with every step of a run recoverable as a term, and to
show those reductions as they happen: a whole small model already writes its
story as one term, and larger ones write theirs a component at a time.

This file records the principles the code is built on. Read it before changing
anything, and update it when a principle changes.

## Principles

1. **One canonical representation.** Every term lives in a `TermStore`: an
   append-only, hash-consed arena of de Bruijn nodes. Equal terms have equal
   `TermId`s. Every format (named text, de Bruijn text, binary lambda calculus,
   graphs, diagrams) converts to or from the store, never directly to another
   format.

2. **Faithful at every step.** Whatever an engine is doing, its state must
   decode to an actual lambda term. Shortcuts (sharing, memoisation, native
   fast paths) are allowed only when the term they stand for stays extractable
   and the result is the one beta-reduction would give.

3. **Types carry the meaning.** Distinct quantities get distinct types
   (`Index`, `Level`, `Depth`, `TermId`, …) even when they are all `u32`
   underneath. No bare integers or strings cross a module boundary when a
   newtype or enum can say what they are. Enums are matched exhaustively.
   These abstractions must compile away: check the layout or the benchmark
   when in doubt.

4. **No host recursion over terms.** A Church numeral for a million is a
   million nodes deep. Anything that walks a term uses an explicit stack
   (`traversal::tabulate` covers the common case). `TermTree` is the only
   exception and is for specifications, tests and small examples only.

5. **Three tiers of reduction, each checked against the one before.**
   `specification` is the textbook definition on trees and is the meaning of
   "correct". `stepper` performs one beta-step at a time on the store and
   exposes every intermediate term. `machine` is the fast engine. A change to
   any of them is tested differentially against the others.

6. **Tests cover the failures too.** Every parser and decoder has tests for
   malformed input, every limit has a test that hits it, and every error
   reports where it happened. Reduction is checked against corpora of
   term / normal-form pairs, not just hand-picked examples. New behaviour
   arrives with its tests in the same commit.

7. **Measure, then optimise.** Performance claims come from the benchmark
   harness, on one core, in the unit natural to the component: beta-steps per
   second for reduction, segments and pixels per second for diagrams.
   Complexity claims are pinned by tests that count operations, never by
   wall time. `unsafe` is denied
   workspace-wide; if a hot path ever needs it, it is confined to one small
   module with a safe interface and a comment on every block.

## Layout

Crates live in `crates/` and depend on each other only downwards in this list:

| crate            | directory         | purpose                                             |
|------------------|-------------------|-----------------------------------------------------|
| `lambda-term`    | `crates/term`     | the store, binders, tables, digests, instantiation  |
| `lambda-syntax`  | `crates/syntax`   | text formats, binary lambda calculus and graphs     |
| `lambda-corpus`  | `crates/corpus`   | collections of terms with known normal forms        |
| `lambda-reduce`  | `crates/reduce`   | specification, stepper and machine                  |
| `lambda-diagram` | `crates/diagram`  | Tromp diagrams: layout, bitmap, export              |
| `lambda-library` | `crates/library`  | typed reusable components and their encodings       |
| `lambda-emulate` | `crates/emulate`  | released models from their files, run as reduction  |
| `lambda-film`    | `crates/film`     | films of reductions: storyboards, cameras, frames   |
| `lambda-cli`     | `crates/cli`      | the `lambda` command                                |
| `lambda-bench`   | `crates/bench`    | throughput of reduction, store, diagrams and models |

Inside a crate, one directory per concept and one file per piece of it. Prefer
a new submodule over a file that does two things.

Test data that more than one crate uses lives in `corpus/` at the top level
and is read through `lambda-corpus`. Data taken from elsewhere sits under
`corpus/external/` with its licence and a note on where it came from.

`docs/` holds what belongs to no one crate: [`docs/models.md`](docs/models.md)
says where every released model comes from and how its reference data was
made, and `docs/images/` holds the pictures the READMEs show, with a page
that gives the command that made each. `scripts/` holds the check, the
measurements and the harnesses that run other people's programs; it is the
only place that runs or restates upstream code.

## Naming

* Spell words out: `argument`, `function`, `occurrences`, `maximum`, not
  `arg`, `fn_`, `occ`, `max`. The accepted exceptions are the node shapes
  `Var`, `Abs`, `App`, because the literature uses them everywhere, the
  constants `MIN` and `MAX`, and format acronyms (BLC, PBM, BMP, PNG, SVG).
* A type is named for what it is (`Instantiator`), a function for what it
  returns or does (`free_depth`, `instantiate`), a test for the fact it checks
  (`lowering_past_a_used_binder_fails`).
* Counting words are fixed: *index* counts binders inward from an occurrence,
  *level* counts binders from the outside, *depth* is how many binders enclose
  a position.

## Conventions shared by every crate

* **Measure on the graph, check, then build.** A term in the store is a
  graph that can be exponentially smaller than the same term as a tree.
  Anything whose output grows with the tree (text, bits, segments, pixels)
  works out its size on the graph first, with saturating arithmetic, checks
  it against a limit the caller chose, and only then allocates. Each such
  producer offers that size as a function of its own and a `write` onto a
  writer; a form that returns a `String` or `Vec` is a convenience on top.
  A size is exact wherever the graph determines it. Where it does not
  (binder names grow with depth, so one shared subterm prints at several
  lengths), the size is exact within the limit and a lower bound beyond it,
  and the type says which.
* **Limits are errors; broken contracts are panics.** A limit that valid
  input can reach (too many binders, too many pixels, an index past its
  range) comes back as a typed error that states what was asked for and
  what the limit is. A panic is for a caller's mistake only: a handle from
  another store, a pixel outside the bitmap. Running out of memory is
  neither: filling the 32-bit handle space of the store or of the machine's
  heap panics like any failed allocation, and a caller who needs a bound on
  growth passes a limit on nodes. A `specification` is exempt, as
  `TermTree` is from the recursion rule: it keeps its textbook signatures
  and states the inputs it is defined for. A limit after which the work
  can go on (fuel, the machine's reading back) is not an error but an
  outcome that carries the paused work; a limit that ends the work is an
  error.
* **An operation takes exactly the limit it enforces**, as a small typed
  value shaped like `Fuel` (with `DEFAULT` and `UNLIMITED`), never a bundle
  in which some fields are ignored.
* **Options** are named `<Verb>Options` (`ParseOptions`, `LayoutOptions`,
  `ExportOptions`), are `Copy` when they own nothing, and are passed by
  value. Entry points come in pairs, `f(…)` and `f_with(…, options)`. No
  function receives a field it ignores. Enums a user chooses between
  (styles, formats, strategies) carry `ALL`, `name()`, `Display` and
  `FromStr`, so the command line never keeps a list of its own.
* **Argument order:** `(store, term, options)` to read a term,
  `(input, store, options)` to build one.
* **Errors:** one enum per stage, and one crate-level `Error` with `From`
  for each when an operation spans stages.
* **Re-exports:** a module is public where callers use it as a namespace
  or read its documentation; every type that appears in a root-exported
  signature is itself root-exported.
* **Workers keep scratch space.** An operation that repeats (stepping,
  laying out one frame per reduction step) is a struct built with its fixed
  choices (`Stepper::new(strategy)`) that keeps its tables between calls;
  the free function is the one-shot convenience on top. A table keyed by
  `TermId` belongs to one store and checks the store's identity.
* **Specifications beyond reduction.** A component with a fast
  implementation keeps a small, plainly correct `specification` on
  `TermTree` and is tested differentially against it.
* **A native stand-in is chosen per component, after comparison, and
  leaves a record.** Components form a hierarchy, from a scalar operation
  through a row, a product of a matrix and a vector and a block to a whole
  forward step, and each level is a term of the library with one native
  definition, written once against an evaluator of its children. In a
  staged run every application is reduced as its term, computed natively,
  both and compared, or descended into, by a policy set for that component
  alone, never for the run as a whole. A component is computed natively
  only on evidence: its term reduced and compared with the native
  computation on the inputs of a real run, on every path it has (the later
  tokens of a generation and its cache, not only the first), with no
  disagreement, and its cost measured. The evidence belongs to the term,
  so a changed definition earns it again, from the bottom of the hierarchy
  up. What was skipped stays recoverable: a run is a straight-line program
  of component applications, itself a term, and its journal holds one
  entry an application, in order, from which that application is rebuilt
  as a term and reduced on its own, to any beta-step, and the term of the
  whole run at that moment reconstructed. A journal grows with the number
  of applications, never with the size of the terms.
* **A run is one session, and its term is the program that session ran.**
  A staged run reduces every application in one session of the machine, so
  what one application forced (a definition compiled, a vector prepared, a
  table held) is found forced by the next. The run's term is the chain of
  bindings the session stands for, and it takes the run's beta-steps and
  one more a binding; so the journal records, for every argument, whether
  it was entered as a value or passed as a root already bound: the two are
  different chains with the same normal forms and different costs. A value
  held across applications says for how long: the session, the step, one
  application, or, for a result carried to the application that takes it
  next, until the cell it was carried in is dropped. What is too large to
  hold as a term (a model's matrices) is kept natively and made a term a row
  at a time, for the application that uses it. A value is data and an
  encoding; a definition is code, named and linked. A matrix carries the form
  of product it is written for as a tag, and one product serves every form,
  so a model's definition names none.
* **Costs are returned values.** "Metrics" means what a run cost
  (`StepperMetrics`, `MachineMetrics`); they are returned, not kept in
  statics or test-only hooks.
* **Plain data has public fields; a type with an invariant has private
  fields and accessors.**

## Commands

```sh
./scripts/check.sh                         # format, lints and tests; run before every commit
cargo test --workspace --all-features      # the tests alone
cargo clippy --workspace --all-targets --all-features
cargo fmt --all
```

## Working agreements

* Commit small, coherent steps and push them regularly.
* A commit message says what changed and why, in the imperative.
* Keep this file and the README in step with the code. The README stays
  short and visual: where the project stands, a line a command, a row a
  family or a model, and pictures the project drew itself (in
  `docs/images`, small, each with the command that made it in
  `docs/images/README.md`). Options, counts and explanations belong in
  `--help`, the crates' documentation and the cost tables, which the
  README links to rather than repeats.
* Every crate has a README.md, its landing page: what it is for, a
  picture where it draws, an example with its output, and a map of its
  modules that matches `src/`. Examples are tested, never pasted: a
  README's Rust blocks run as doctests through a `ReadmeDoctests` item in
  its `lib.rs`, and every `$ lambda …` line of a `console` block runs in
  `lambda-cli`'s tests against the output shown under it.
* When several people or agents work at once, each has a working copy and
  a branch of its own (`git worktree`), stays inside the directories it was
  given, and commits there in small green steps; whoever coordinates checks
  each branch against the whole workspace and brings it onto `main`. A
  problem found in someone else's crate is reported, with a failing test if
  possible, rather than patched in passing.
* The stash belongs to the repository, not to a working copy: with several
  working copies, one's `git stash pop` takes another's entry. Do not use
  it; commit work in progress on your own branch and tidy it before handing
  over.
* Released models and their reference programs are downloaded outside the
  repository and treated as untrusted data: our own readers parse them, and
  no code of theirs is copied or transliterated in. The one exception is
  `scripts/reference`, which runs a reference's own code to make reference
  data, says what it restates and under which licence, and is never built
  or imported by the crates. Tests build the small
  files they read, the malformed ones included.
* A breaking change to a public item is made by the owner of that item, in
  one commit that also makes the edit it forces at every call site in the
  other crates, and nothing else there, so that the workspace is green at
  every commit.
* The cost table in `crates/library/src/cost/table.md` pins the machine's
  beta-step, instruction and thunk counts. A change to `lambda-reduce` is
  also checked with `cargo test -p lambda-library`: the cost tables pin its
  counts of work, and the laws of memory what it keeps alive. If the counts moved
  on purpose, regenerate the table with
  `cargo run -p lambda-library --example cost_table > crates/library/src/cost/table.md`
  and say why in the commit message.
  `components/model/transformer/parts.md` says where the beta-steps of a
  transformer's forward pass go, part by part, and is regenerated the same
  way (`cost_table model-parts`).
  `components/control/costs.md` holds what the control family's programs
  cost, natively and as terms (the imperative programs on both arithmetics,
  lazy and strict, and the machines' programs in both forms), and is
  regenerated the same way (`cost_table control-programs`).
  `components/model/llama/recompute.md` sets a step of the Llama with its
  cache beside the same position recomputed from the whole text, part by
  part and at the sizes of two released models, and is regenerated the
  same way (`cost_table llama-cache`).
  `components/display/interleaved/costs.md` sets what writing costs on
  an interleaved display beside a text display, on the page of the
  stories model's film, and is regenerated the same way
  (`cost_table display-text`).
  Prose quotes no count that a table holds: it points at the table, or
  states a ratio or a shape, so that a cheaper definition cannot leave it
  stale.
  `normal_order.md` beside the cost table holds the counts of normal-order reduction,
  which belong to the definitions and not to an engine: no change to
  `lambda-reduce` may move it, and it is regenerated only when a
  definition changes.
* A component's cost is stated as a law in `lambda_library::cost::law`, and
  the kind of law says how long it holds. A growth law (the degree of a
  polynomial and a band for its leading coefficient) holds whatever the
  machine does inside and is never regenerated. A closed form is an exact
  count, pinned in `crates/library/src/cost/law/closed_forms.md` and
  regenerated with a reason, like the cost table
  (`cargo run -p lambda-library --example cost_table closed-forms`). A
  sharing pair asserts work the machine repeats today, and is meant to fail
  the day the machine learns to share it. A law names its unit (beta-steps,
  instructions, thunks or peak survivors) and carries the machine options it
  is measured with, so memory is stated as a law too. Survivors are seen
  only when the machine collects, so a memory law is a bound, not an exact
  polynomial, and it fixes its own collection policy.
* Inside `lambda-library`, components live under `components/<family>/<group>`.
  A new group is its own directory plus two lines in its family's module; a
  new family is one module, one line in `components/standard.rs` and its
  re-export. Nothing else is edited to register either.
* Small machinery is written once, in the lowest crate that can hold it:
  reading definition files and showing source excerpts in `lambda-syntax`,
  named options, tables keyed by `TermId`, the digest of a term and the
  limit on nodes in `lambda-term`. Before
  writing a helper, look for it below; if two crates need it, move it down.
