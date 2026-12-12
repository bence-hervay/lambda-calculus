//! Terms that are large before anything is reduced.
//!
//! A program assembled from components carries its data with it: tables of
//! constants, each a closed term of its own. These workloads keep the
//! reduction the same and make the program around it larger, so that what
//! grows with the size is the cost of *having* a large term: compiling it,
//! and whatever the machine does per collection in proportion to the
//! program rather than to what is alive.

pub mod table;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![table::workload()]
}
