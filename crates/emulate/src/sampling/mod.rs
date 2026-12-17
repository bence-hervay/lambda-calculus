//! Choosing tokens from float scores: greedily, or drawn at a
//! temperature from a seeded generator, natively, for the native runs
//! that make text to measure on. A token chosen from integer logits is an
//! application of the library's components:
//! [`Runner::choose`](crate::run::Runner::choose).

mod choice;
#[cfg(test)]
mod tests;

pub use self::choice::{Choice, Sampler, first_greatest};
/// The seeded generator the native choice draws from: Steele, Lea and
/// Flood's `SplitMix64`, kept with the project's other generators.
pub use lambda_term::random::SplitMix64;
