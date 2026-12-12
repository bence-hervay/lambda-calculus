//! Choosing tokens: greedily, or drawn at a temperature from a seeded
//! generator, natively. What a forward pass in lambda calculus will draw
//! with is the control family's generator; this is for the native runs
//! that make text to measure on.

mod choice;
mod generator;

pub use self::choice::{Choice, Sampler};
pub use self::generator::SplitMix64;
