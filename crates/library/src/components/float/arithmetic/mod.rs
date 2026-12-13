//! The sum, the difference, the product, the quotient and the square root
//! of floats, correctly rounded.
//!
//! Each takes the [format](super::formats) first and two numbers of it:
//! `float_add float32 x y`. Applied to a format and kept, an operation has
//! done what depends on the format once.
//!
//! # Cost
//!
//! The [laws](crate::cost::law) of the group bound what a chain of
//! operations costs in each format, every operation after the format is
//! worked out. `float_multiply format x` prepares the significand of `x`
//! once in the accumulator (`accumulator_multiplier`) and works out its
//! exponent less the bias once: kept, as an entry of a vector is for every
//! row of a matrix, it multiplies every further number by reading that
//! number's significand two bits at a time. In binary32 the product of the
//! significands and reading it back are then about three quarters of a
//! product, and the exponent and the walk that rounds are the rest. A
//! number of a narrower format of the same exponents, a weight of bfloat16
//! times an activation of binary32, is read in its own bits by
//! `float_multiply_widened`: a third of the digits to read, and a product
//! a third shorter to read back and to round. Used once, preparing
//! costs about what it saves, and more than that in the formats of 16 bits
//! and fewer. A sum costs about two and a half times the addition of its
//! significands: the rest is the difference of the exponents, the shift
//! that aligns the significands and the walk that rounds the result. A
//! quotient of normal numbers costs a little under two products: one trial
//! subtraction for each bit of the quotient, against the divisor compiled
//! once into a chain of closures that knows its bits, so that a trial reads
//! only the remainder. `float_divide_by format y` takes the divisor first
//! and, kept, compiles it once for every dividend; the chain is cheap to
//! build beside the trials, so this saves about a twentieth of a quotient.
//! A square root costs between two and three products.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::float::specification;
use crate::number::{Floating, Integer};
use crate::reference::native::{binary, curried, ternary};
use crate::typed::{Float, FloatFormat, Function2, Function3, Function4, Signed};

component_group! {
    /// Sums, differences, products, quotients and square roots of floats.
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

    /// `x · w` for `x` of a format and `w` of a narrower one of as many
    /// bits of exponent, as bfloat16 is to binary32, rounded to the
    /// nearest in `x`'s format: the product of `x` with `w` widened, which
    /// is exact, but `w`'s significand read in its own bits. The narrow
    /// format comes first: `float_multiply_widened bfloat16 float32 x w`.
    multiply_widened[Q = 8, P = 24, W = 8] = "float_multiply_widened":
        Function4<FloatFormat<Q, W>, FloatFormat<P, W>, Float<P, W>, Float<Q, W>, Float<P, W>>
        => curried(|(): (), (): (), left: Floating<P, W>, right: Floating<Q, W>| {
            left * specification::convert::<Q, W, P, W>(right)
        });

    /// `x / y` with the divisor first: `float_divide_by format y x`.
    /// Applied to `y` once and kept, it has compiled the significand of
    /// `y` for every dividend it is given, as a softmax divides every
    /// entry by one sum.
    divide_by[P = 24, W = 8] = "float_divide_by":
        Function3<FloatFormat<P, W>, Float<P, W>, Float<P, W>, Float<P, W>>
        => ternary(|(): (), divisor: Floating<P, W>, dividend: Floating<P, W>| dividend / divisor);

    /// `x / y`, rounded to the nearest, a tie to the even significand: an
    /// infinity of the two signs for a number other than zero over zero,
    /// and the NaN for `0/0` and `∞/∞`.
    divide[P = 24, W = 8] = "float_divide":
        Function3<FloatFormat<P, W>, Float<P, W>, Float<P, W>, Float<P, W>>
        => ternary(|(): (), left: Floating<P, W>, right: Floating<P, W>| left / right);

    /// `√x`, rounded to the nearest, a tie to the even significand: the NaN
    /// below zero, and `−0` for `−0`.
    square_root[P = 24, W = 8] = "float_square_root":
        Function2<FloatFormat<P, W>, Float<P, W>, Float<P, W>>
        => binary(|(): (), number: Floating<P, W>| number.square_root());

    /// `x · 2^n` for an integer `n` (IEEE 754 scaleB), rounded where it
    /// falls among the subnormals or past the largest number.
    scale_b[P = 24, W = 8] = "float_scale_b":
        Function3<FloatFormat<P, W>, Float<P, W>, Signed, Float<P, W>>
        => ternary(|(): (), number: Floating<P, W>, scale: Integer| {
            let scale = i64::try_from(&scale)
                .unwrap_or(if scale.is_negative() { i64::MIN } else { i64::MAX });
            number.scale_b(scale)
        });

    /// `a + x · y` with two roundings, the product's and then the sum's:
    /// the step of a dot product as a loop does it.
    add_product[P = 24, W = 8] = "float_add_product":
        Function4<FloatFormat<P, W>, Float<P, W>, Float<P, W>, Float<P, W>, Float<P, W>>
        => curried(|(): (), sum: Floating<P, W>, left: Floating<P, W>, right: Floating<P, W>| {
            sum.add_product(left, right)
        });
}
