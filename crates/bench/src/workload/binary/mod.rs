//! Arithmetic on binary numerals.
//!
//! A binary numeral is a Scott-encoded list of bits, lowest first. Its
//! operations are short recursions that rebuild a few constructors and
//! share the rest, which is how the component library will do arithmetic.

pub mod counter;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![counter::workload()]
}
