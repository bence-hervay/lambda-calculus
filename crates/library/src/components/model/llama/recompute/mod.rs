//! What a step costs with the cache of keys and values, against the same
//! position recomputed from the whole text, at the sizes of stories260K
//! and of `SmolLM2`-135M: the tables the documentation of the group
//! includes.
//!
//! A step is a straight line of applications. Recomputing position `p`
//! from the whole text makes the applications of the steps with the cache
//! at positions 1 to `p`, less the final normalisation and the classifier
//! at every position before `p`, whose scores nobody reads; a test holds
//! that identity exactly on a small model. The tables add up its parts:
//! every part reduced once at its size, on inputs drawn as a released
//! model's are, and counted as often as a step makes it.

use lambda_reduce::{CollectionPolicy, MachineOptions};

mod cost;
mod measure;
mod parts;
mod table;
#[cfg(test)]
mod tests;

pub use self::cost::{Cost, ModelCosts, PartCost, PositionalCost, RecomputeCosts, Scaled, When};
#[cfg(test)]
pub(super) use self::parts::applications;

/// The positions the tables give.
pub const POSITIONS: [usize; 4] = [1, 16, 64, 256];

/// The machine every part is reduced on: closed subterms shared, and a
/// collection whenever the heap has doubled from 64 objects, so that the
/// memory a part keeps is seen.
pub const COLLECTING: MachineOptions = MachineOptions {
    collection: CollectionPolicy {
        minimum_objects: 64,
        growth_factor: 2,
        young_objects: usize::MAX,
    },
    ..MachineOptions::DEFAULT
};
