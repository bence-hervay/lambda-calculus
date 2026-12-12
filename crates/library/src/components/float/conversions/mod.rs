//! Conversions of floats: to and from their bit patterns.
//!
//! A bit pattern is a [binary numeral](crate::components::natural::binary)
//! read as IEEE 754 lays it out (clause 3.4): the fraction in the lowest
//! `p − 1` bits, the biased exponent in the next `w`, the sign on top.
//! Every pattern of a NaN reads as the one NaN, and so does a pattern too
//! wide for the format; the NaN's own pattern is the quiet one with no
//! payload.

#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::{Floating, Natural};
use crate::reference::native::binary;
use crate::typed::{Binary, Float, FloatFormat, Function2};

component_group! {
    /// Bit patterns of floats.
    pub struct FloatConversions {
        family: "float",
        group: "conversions",
        names: Naming::Prefixed(&["float"]),
        definitions: include_str!("definitions.lam"),
    }

    /// The number of a bit pattern, the NaN for any NaN's pattern and for
    /// a pattern wider than the format.
    from_bits[P = 24, W = 8] = "float_from_bits":
        Function2<FloatFormat<P, W>, Binary, Float<P, W>>
        => binary(|(): (), pattern: Natural| from_pattern::<P, W>(&pattern));

    /// The bit pattern of a number.
    to_bits[P = 24, W = 8] = "float_to_bits":
        Function2<FloatFormat<P, W>, Float<P, W>, Binary>
        => binary(|(): (), number: Floating<P, W>| Natural::from(number.to_bits()));
}

/// The number of a pattern, the NaN for one too wide for the format.
fn from_pattern<const P: usize, const W: usize>(pattern: &Natural) -> Floating<P, W> {
    u64::try_from(pattern)
        .ok()
        .and_then(|bits| Floating::from_bits(bits).ok())
        .unwrap_or(Floating::NAN)
}
