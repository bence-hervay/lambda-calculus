# Working on this repository

A toolkit for the pure untyped lambda calculus: parse and print terms, convert
between formats, reduce them to normal form, draw them, and build large terms
out of reusable, typed components. The long-term goal is to assemble something
as large as a tiny transformer as one real lambda term and still run it.

This file records the principles the code is built on. Read it before changing
anything, and update it when a principle changes.

## Principles

1. **One canonical representation.** Every term lives in a `TermStore`: an
   append-only, hash-consed arena of de Bruijn nodes. Equal terms have equal
   `TermId`s. Every format (named text, de Bruijn text, binary lambda calculus,
   diagrams) converts to and from the store, never directly to another format.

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
   (`traversal::fold` covers the common case). `TermTree` is the only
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
   harness, stated as beta-steps per second on one core. `unsafe` is denied
   workspace-wide; if a hot path ever needs it, it is confined to one small
   module with a safe interface and a comment on every block.

## Layout

Crates live in `crates/` and depend on each other only downwards in this list:

| crate            | directory         | purpose                                             |
|------------------|-------------------|-----------------------------------------------------|
| `lambda-term`    | `crates/term`     | the store, binder types, shifting and instantiation |
| `lambda-syntax`  | `crates/syntax`   | text formats and binary lambda calculus             |
| `lambda-corpus`  | `crates/corpus`   | collections of terms with known normal forms        |
| `lambda-reduce`  | `crates/reduce`   | specification, stepper and machine                  |
| `lambda-diagram` | `crates/diagram`  | Tromp diagrams: layout, bitmap, export              |
| `lambda-library` | `crates/library`  | typed reusable components and their encodings       |
| `lambda-cli`     | `crates/cli`      | the `lambda` command                                |
| `lambda-bench`   | `crates/bench`    | throughput workloads and reports                    |

Inside a crate, one directory per concept and one file per piece of it. Prefer
a new submodule over a file that does two things.

Test data that more than one crate uses lives in `corpus/` at the top level
and is read through `lambda-corpus`. Data taken from elsewhere sits under
`corpus/external/` with its licence and a note on where it came from.

## Naming

* Spell words out: `argument`, `function`, `occurrences`, not `arg`, `fn_`,
  `occ`. The node shapes `Var`, `Abs`, `App` are the one accepted exception,
  because the literature uses them everywhere.
* A type is named for what it is (`Instantiator`), a function for what it
  returns or does (`free_depth`, `instantiate`), a test for the fact it checks
  (`lowering_past_a_used_binder_fails`).
* Counting words are fixed: *index* counts binders inward from an occurrence,
  *level* counts binders from the outside, *depth* is how many binders enclose
  a position.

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
* Keep this file and the README in step with the code.
* When several people or agents work at once, each stays inside the
  directories it was given, formats and checks only its own crate
  (`cargo fmt -p`, `cargo clippy -p`, `cargo test -p`), and leaves commits to
  whoever coordinates the work. A problem found in someone else's crate is
  reported, with a failing test if possible, rather than patched in passing.
