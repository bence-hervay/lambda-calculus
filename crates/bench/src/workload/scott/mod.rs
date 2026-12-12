//! Recursion over Scott-encoded data.
//!
//! A Scott-encoded value is its own case distinction, so each step of a
//! recursion is a handful of beta-steps on small closures, the way a
//! functional program runs: many short-lived thunks, a deep chain of
//! pending work, and results built from constructors.

pub mod fibonacci;
pub mod list_sum;

use super::Workload;
use super::terms::Definition;

/// Scott numerals: zero, successor, addition by recursion on the first
/// argument, and the conversion from a Church numeral.
pub const NUMERALS: &[Definition] = &[
    ("szero", "λz s. z"),
    ("ssucc", "λn z s. s n"),
    ("sadd", "Y (λr m n. m n (λp. ssucc (r p n)))"),
    ("tos", "λn. n ssucc szero"),
];

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![fibonacci::workload(), list_sum::workload()]
}
