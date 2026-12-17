//! Terms built node by node in the store, with no engine: the work is the
//! store's table of nodes by their contents.
//!
//! Every node a reduction reads back, and every term a program builds,
//! goes through that table. These workloads build a term of one shape
//! directly, on an [`Engine`](super::Engine) of their own, so that the
//! time is the table's alone, at sizes where the table is far larger than
//! any cache and how evenly its hashes spread decides what it costs.

pub mod spine;

use super::Workload;

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![spine::workload()]
}
