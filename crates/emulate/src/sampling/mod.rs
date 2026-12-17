//! Choosing tokens from float scores: greedily, or drawn at a
//! temperature from a seeded generator, natively, for the native runs
//! that make text to measure on. A token chosen from integer logits is an
//! application of the library's components:
//! [`Runner::choose`](crate::run::Runner::choose).

mod choice;
mod generator;
#[cfg(test)]
mod tests;

pub use self::choice::{Choice, Sampler, first_greatest};
pub use self::generator::SplitMix64;
