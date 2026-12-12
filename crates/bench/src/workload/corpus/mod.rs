//! Suites of terms with known normal forms, taken from elsewhere.
//!
//! The other families are each one term chosen to stress one thing. A suite
//! is many small terms nobody here wrote, in many encodings, so its time is
//! spread over compiling, short evaluations and read-back in the proportions
//! of ordinary use, and its result is checked against normal forms computed
//! by another implementation.

pub mod strong_reduction_tests;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![strong_reduction_tests::workload()]
}
