//! Arithmetic on Church numerals.
//!
//! A Church numeral is its own loop, so these workloads are dominated by
//! numerals applied to functions: deep chains of suspended applications
//! that are forced once and shared.

pub mod factorial;
pub mod fibonacci;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![fibonacci::workload(), factorial::workload()]
}
