//! The sum, the difference and the product of floats, correctly rounded.
//!
//! Each takes the [format](super::formats) first and two numbers of it:
//! `float_add float32 x y`. Applied to a format and kept, an operation has
//! done what depends on the format once.
//!
//! # Cost
//!
//! The [laws](crate::cost::law) of the group bound what a chain of
//! operations costs in each format, every operation after the format is
//! worked out. In binary32, on numbers of similar magnitudes, the product
//! of the significands by `binary_multiply` takes about four fifths of a
//! product, and the product about three quarters of a step `a + w · x`. A
//! sum costs about two and a half times the addition of its significands:
//! the rest is the difference of the exponents, the shift that aligns the
//! significands and the walk that rounds the result.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Floating;
use crate::reference::native::{curried, ternary};
use crate::typed::{Float, FloatFormat, Function3, Function4};

component_group! {
    /// Sums, differences and products of floats.
    pub struct FloatArithmetic {
        family: "float",
        group: "arithmetic",
        names: Naming::Prefixed(&["float"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `x + y`, rounded to the nearest, a tie to the even significand.
    add[P = 24, W = 8] = "float_add":
        Function3<FloatFormat<P, W>, Float<P, W>, Float<P, W>, Float<P, W>>
        => ternary(|(): (), left: Floating<P, W>, right: Floating<P, W>| left + right);

    /// `x − y`, rounded to the nearest, a tie to the even significand.
    subtract[P = 24, W = 8] = "float_subtract":
        Function3<FloatFormat<P, W>, Float<P, W>, Float<P, W>, Float<P, W>>
        => ternary(|(): (), left: Floating<P, W>, right: Floating<P, W>| left - right);

    /// `x · y`, rounded to the nearest, a tie to the even significand.
    multiply[P = 24, W = 8] = "float_multiply":
        Function3<FloatFormat<P, W>, Float<P, W>, Float<P, W>, Float<P, W>>
        => ternary(|(): (), left: Floating<P, W>, right: Floating<P, W>| left * right);

    /// `a + x · y` with two roundings, the product's and then the sum's:
    /// the step of a dot product as a loop does it.
    add_product[P = 24, W = 8] = "float_add_product":
        Function4<FloatFormat<P, W>, Float<P, W>, Float<P, W>, Float<P, W>, Float<P, W>>
        => curried(|(): (), sum: Floating<P, W>, left: Floating<P, W>, right: Floating<P, W>| {
            sum.add_product(left, right)
        });
}
