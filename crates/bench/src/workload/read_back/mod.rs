//! Results so large that building them in the store is the work.
//!
//! The machine reads a normal form back node by node into the term store,
//! which interns each one. When the normal form is far larger than the
//! computation that leads to it, the run measures the store's interning
//! rather than the machine's evaluation, and the number of beta-steps per
//! second says little: compare such runs by their time.

pub mod power;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![power::workload()]
}
