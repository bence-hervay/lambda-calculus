//! Loops that do nothing but beta-steps and keep almost nothing alive.
//!
//! These measure the machine's inner loop on its own: no result to speak of
//! is built, and nearly everything allocated is garbage by the next
//! collection.

pub mod flip;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![flip::workload()]
}
