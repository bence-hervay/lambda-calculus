//! What the laws of memory of the family have in common.
//!
//! A law of memory counts what survives a collection, on a machine that
//! collects at every chance, and runs a loop for `64k` rounds: the machine
//! sees memory only when it collects, at moments that the size decides, and
//! over more rounds those moments matter less. A loop that keeps memory for
//! every round then keeps it in steps, a staircase whose height per size
//! lies in a band (`Bounded { degree: 1 }`); one that keeps none stays
//! under a ceiling (`Bounded { degree: 0 }`).
//!
//! The count of a lazy law is what survived the last collection before the
//! run ended, not what the run keeps at its end: the rounds since that
//! collection are not in it, and how many they are depends on when the
//! machine looked. The bottom of a lazy band holds because this machine
//! looks often. On one that looks less often, three of them would not hold
//! (the engines owner's measurement): `loop_repeat` would see 43.7 objects
//! a size against a bottom of 45 (51.6 here), `loop_while` beside a flag
//! 446 against 450 (510 here), and the store's lazy law 506 against 520
//! (640 here). A lazy band is a statement about this machine, and is not
//! widened for another.

use lambda_reduce::{CollectionPolicy, MachineOptions};

/// The machine of the laws of memory: it collects whenever the heap has
/// doubled, from the start.
pub(super) const COLLECTING: MachineOptions =
    MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };

/// The rounds of a loop in a law of memory, for each unit of the size.
pub(super) const ROUNDS_PER_SIZE: u64 = 64;
