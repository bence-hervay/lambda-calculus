//! What the laws of memory of the family have in common.
//!
//! A law of memory counts what survives a collection, on a machine that
//! collects at every chance, and runs a loop for `64k` rounds: the machine
//! sees memory only when it collects, at moments that the size decides, and
//! over more rounds those moments matter less. A loop that keeps memory for
//! every round then keeps it in steps, a staircase whose height per size
//! lies in a band (`Bounded { degree: 1 }`); one that keeps none stays
//! under a ceiling (`Bounded { degree: 0 }`).

use lambda_reduce::{CollectionPolicy, MachineOptions};

/// The machine of the laws of memory: it collects whenever the heap has
/// doubled, from the start.
pub(super) const COLLECTING: MachineOptions =
    MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };

/// The rounds of a loop in a law of memory, for each unit of the size.
pub(super) const ROUNDS_PER_SIZE: u64 = 64;
