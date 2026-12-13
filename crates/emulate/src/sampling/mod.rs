//! Choosing tokens from float scores: greedily, or drawn at a
//! temperature from a seeded generator, natively, for the native runs
//! that make text to measure on. A token chosen from integer logits is a
//! step with a term, the library's sampler:
//! [`SampleSteps`](crate::staged::SampleSteps).

mod choice;
mod generator;

pub use self::choice::{Choice, Sampler};
pub use self::generator::SplitMix64;
