//! What an evaluation costs, and what that says about Church and binary
//! numerals.
//!
//! # What is measured
//!
//! [`measure`] reduces a term to normal form on a private copy and returns
//! a [`Measurement`]:
//!
//! * **Machine beta-steps** (`machine.beta_steps`): how often the
//!   call-by-need machine handed an argument to an abstraction. Arguments
//!   are shared: one that is used five times is still evaluated once. This
//!   is the unit of [`Fuel`](lambda_reduce::Fuel), and the number that says
//!   how much *reduction* a computation takes.
//! * **Instructions** (`machine.instructions`): every transition of the
//!   machine, which besides the beta-steps includes looking up variables,
//!   storing shared results and reading the normal form back into a term.
//!   This is the number closest to running time. It cannot fall below the
//!   size of the result: a Church numeral for a million takes millions of
//!   instructions to produce, however few beta-steps lead to it.
//! * **Thunks** (`machine.thunks_created`): the suspended arguments the
//!   machine allocated.
//! * **Normal-order beta-steps and substitutions** (`normal_order`): what
//!   the textbook strategy does, which always contracts the leftmost
//!   outermost redex and shares nothing. The
//!   [stepper](lambda_reduce::stepper) counts its steps and, as
//!   substitutions, the variable occurrences that the steps replaced by an
//!   argument. The stepper builds every intermediate term and is slower by
//!   orders of magnitude, so [`NormalOrder`] says whether it runs and how
//!   far it may go, and a [`NormalOrderCost`] says what came of it:
//!   numbers, or the limit that was reached.
//! * **Result nodes** (`result.tree_nodes`): the size of the normal form,
//!   written out as a tree.
//!
//! [`measure_with`] takes [`MeasureOptions`]: the options of the machine,
//! on which its numbers depend, and the limits of normal order.
//!
//! Where the machine and the stepper take the same number of beta-steps,
//! nothing was ever duplicated and sharing made no difference. Where they
//! differ, the difference is work that sharing saved: for the binary
//! factorial of 3 it is more than nine steps in ten.
//!
//! Every measurement is deterministic. It depends on the definitions of the
//! components and on how the engines count, and on nothing else.
//!
//! # Two kinds of number, kept apart
//!
//! The numbers of this module change for different reasons, and the tables
//! and the tests are divided accordingly:
//!
//! * What **the machine** did depends on how the machine works. If it
//!   learns to share more, or counts its instructions differently, these
//!   numbers move, and the table below is regenerated with the reason
//!   stated.
//! * What **normal order** did, and how large the result is, depends on the
//!   term alone. No change to an engine can move these numbers; only a
//!   change to a definition can.
//! * **Laws** are what the tests assert about growth and about Church
//!   against binary: a doubling, a band, a number from which one is
//!   cheaper. They hold whatever the machine does internally and are never
//!   adjusted to it. The module [`law`] is where a group declares its own:
//!   a degree and a band for the leading coefficient, checked by exact
//!   finite differences, next to the exact closed forms, which are machine
//!   counts and regenerated like the table below.
//!
//! # What the machine does
//!
//! Each [`Operation`] on a number `n`, in both [`Numerals`].
//!
#![doc = include_str!("table.md")]
//!
//! This is [`CostTable::standard`], printed with the columns
//! [`CostColumns::Machine`]. A test compares it with this documentation;
//! after a change to the machine that moves the numbers, regenerate it and
//! say in the commit why they moved:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table > crates/library/src/cost/table.md
//! ```
//!
//! # What normal order does
//!
#![doc = include_str!("normal_order.md")]
//!
//! The same table with the columns [`CostColumns::NormalOrder`], pinned by
//! a test of its own. A change to an engine never requires this file to be
//! regenerated; if the test fails after one, the engine is wrong. After a
//! change to a definition:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table normal-order \
//!     > crates/library/src/cost/normal_order.md
//! ```
//!
//! # What the numbers say
//!
//! **Church numerals** do their arithmetic in a handful of beta-steps and
//! pay for it in the size of the result. For every `n` from one on, the
//! successor takes 3 beta-steps and addition 6, but `2n + 11` and `4n + 16`
//! instructions. Multiplication takes `n + 4` beta-steps and at least as
//! many instructions as its result has nodes, which is `2n² + 3`. What is
//! not built into the representation is expensive: the predecessor takes
//! `2n + 5` beta-steps, and comparison, which races the two numerals
//! against each other, `8n + 20`.
//!
//! **Binary numerals** pay per bit. The successor and the predecessor take
//! 8 beta-steps per bit, comparison 13 and addition, two bits a step, 11, so
//! that doubling the length of a number doubles their cost. Multiplication
//! costs an addition or a subtraction for every signed digit of the first
//! number, of which there are about a third of its bits: it is quadratic
//! in the length and grows about fourfold, but linear in a run of ones.
//!
//! From which `n` on the binary numerals are cheaper, as found by
//! [`crossover`] among the numbers it checks:
//!
//! | operation       | fewer beta-steps      | fewer instructions |
//! | :-------------- | :-------------------- | :----------------- |
//! | `n + 1`         | never (Church: 3)     | `n ≥ 64`           |
//! | `n - 1`         | `n ≥ 17`              | `n ≥ 9`            |
//! | `n + n`         | never (Church: 6)     | `n ≥ 49`           |
//! | `n × n`         | between 725 and 1024  | `n ≥ 14`           |
//! | `compare n n`   | `n ≥ 3`               | `n ≥ 3`            |
//! | `n = n`         | every `n`             | every `n`          |
//! | `n!`            | `n ≥ 3`               | `n ≥ 3`            |
//! | dot product     | below 4096            | `n ≥ 15`           |
//!
//! So binary numerals win everywhere by the measure that tracks running
//! time, from two-digit numbers on, and from three on wherever a number is
//! inspected rather than only built. Counting beta-steps alone flatters
//! the Church numerals, whose addition and multiplication merely compose
//! functions and leave the work to whoever reads the result.
//!
//! Every number in this section is an exact count of the machine as it is
//! and is asserted by a test (`cost/tests/machine.rs`), so that the prose
//! cannot drift from the code; the two entries given as ranges lie where
//! Church numerals are too big to be measured number by number, and are
//! asserted as ranges (`cost/tests/laws.rs`). The example `crossovers`
//! prints the searches, and with the argument `dense` narrows those two
//! down by measuring the binary operation at every `n` up to 16 384 and
//! comparing it with a formula for the Church numerals that it first checks
//! against measurements:
//!
//! ```sh
//! cargo run --release -p lambda-library --example crossovers dense
//! ```
//!
//! # A rule for writing components
//!
//! The first versions of the binary components were slower by orders of
//! magnitude. They built the result of a recursive call in place,
//! `λe z o. o (self r)`, which puts the call under the binders of the
//! constructor. Such a numeral is a value at once, and every time it is
//! taken apart the call under its binders starts afresh; a number that
//! several later operations read is recomputed by each of them. Handing the
//! rest to a constructor function as an argument,
//! `binary_double_plus_one (self r)`, denotes the same numeral and lets the
//! machine share the rest between all its readers. The tests of the
//! [binary components](crate::components::natural::binary) keep an example
//! of the difference.

mod crossover;
pub mod law;
mod measure;
mod table;
#[cfg(test)]
mod tests;
mod workload;

pub use self::crossover::{BinaryWins, Crossover, checked_numbers, crossover};
pub use self::measure::{
    CostError, DEFAULT_FUEL, DEFAULT_NODE_LIMIT, MeasureOptions, Measurement, NormalOrder,
    NormalOrderCost, measure, measure_with,
};
pub use self::table::{CostColumns, CostMarkdown, CostTable, Row};
pub use self::workload::{Numerals, Operation};
