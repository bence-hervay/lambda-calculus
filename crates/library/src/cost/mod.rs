//! What an evaluation costs, and what that says about Church and binary
//! numerals.
//!
//! # What is measured
//!
//! [`measure`] reduces a term to normal form on a private copy and returns
//! its [`Cost`]:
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
//!   orders of magnitude, so a [`Budget`] says how far it may go; a
//!   workload beyond it has no normal-order numbers (`-` in the table).
//! * **Result nodes** (`result.tree_nodes`): the size of the normal form,
//!   written out as a tree.
//!
//! Where the machine and the stepper take the same number of beta-steps,
//! nothing was ever duplicated and sharing made no difference. Where they
//! differ, the difference is work that sharing saved: the binary factorial
//! of 3 takes 229 beta-steps on the machine and 3472 in normal order.
//!
//! Every measurement is deterministic. It depends on the definitions of the
//! components and on how the engines count, and on nothing else.
//!
//! # Measured costs
//!
//! Each [`Operation`] on a number `n`, in both [`Numerals`]:
//!
#![doc = include_str!("table.md")]
//!
//! The table is [`CostTable::standard`], printed. A test compares it with
//! this documentation; after a change that moves the numbers, regenerate it:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table > crates/library/src/cost/table.md
//! ```
//!
//! # What the numbers say
//!
//! **Church numerals** do their arithmetic in a handful of beta-steps and
//! pay for it in the size of the result. The successor takes 3 beta-steps
//! and addition 6, whatever the number, but `2n + 11` and `4n + 16`
//! instructions. Multiplication takes `n + 4` beta-steps and about `2n²`
//! instructions, because its result has `2n² + 3` nodes. What is not built
//! into the representation is expensive: the predecessor takes `2n + 5`
//! beta-steps, and comparison, which subtracts by repeated predecessors,
//! about `2n²`.
//!
//! **Binary numerals** pay per bit. The successor and the predecessor take
//! 8 beta-steps per bit, comparison 13 and addition 16, so that doubling the
//! length of a number doubles their cost; shift-and-add multiplication is
//! quadratic in the length and grows about fourfold. A number of 32 bits is
//! incremented in 263 beta-steps and squared in 14 983.
//!
//! From which `n` on the binary numerals are cheaper, as found by
//! [`crossover`]:
//!
//! | operation       | fewer beta-steps  | fewer instructions |
//! | :-------------- | :---------------- | :----------------- |
//! | `n + 1`         | never (Church: 3) | `n ≥ 64`           |
//! | `n - 1`         | `n ≥ 17`          | `n ≥ 9`            |
//! | `n + n`         | never (Church: 6) | `n ≥ 76`           |
//! | `n × n`         | `n ≥ 1536`        | `n ≥ 16`           |
//! | `compare n n`   | every `n`         | every `n`          |
//! | `n = n`         | every `n`         | every `n`          |
//! | `n!`            | `n ≥ 3`           | `n ≥ 3`            |
//! | dot product     | `n ≥ 2048`        | `n ≥ 16`           |
//!
//! So binary numerals win everywhere by the measure that tracks running
//! time, from two-digit numbers on, and they win at once wherever a number
//! is inspected rather than only built. Counting beta-steps alone flatters
//! the Church numerals, whose addition and multiplication merely compose
//! functions and leave the work to whoever reads the result.
//!
//! The crossovers are those of
//! `cargo run -p lambda-library --example crossovers`, which checks the
//! [`checked_numbers`] up to each operation's
//! [`crossover_limit`](Operation::crossover_limit). The two large ones lie
//! where Church numerals are too big to be measured number by number. They
//! were confirmed by running the example with the argument `dense`, which
//! measures the binary operation at every `n` up to 16 384 and compares it
//! with a formula for the Church numerals: `n + 4` beta-steps for the square
//! (checked against measurements up to 1024) and `4n + 154` for the dot
//! product (checked up to 256). The last numbers at which the Church
//! numerals take no more beta-steps than the binary ones are 1535 and 2047.
//!
//! # A rule for writing components
//!
//! The first versions of the binary components were slower by orders of
//! magnitude: the factorial of 20 took 29 101 531 beta-steps on the machine
//! instead of 10 958. They built the result of a recursive call in place,
//! `λe z o. o (self r)`, which puts the call under the binders of the
//! constructor. Such a numeral is a value at once, and every time it is
//! taken apart the call under its binders starts afresh; a number that
//! several later operations read is recomputed by each of them. Handing the
//! rest to a constructor function as an argument,
//! `binary_double_plus_one (self r)`, denotes the same numeral and lets the
//! machine share the rest between all its readers. The tests of the
//! [binary components](crate::components::binary) keep an example of the
//! difference.

mod crossover;
mod measure;
mod table;
#[cfg(test)]
mod tests;
mod workload;

pub use self::crossover::{BinaryWins, Crossover, checked_numbers, crossover};
pub use self::measure::{Budget, Cost, CostError, measure};
pub use self::table::{CostTable, Row};
pub use self::workload::{Numerals, Operation, UnknownName};
