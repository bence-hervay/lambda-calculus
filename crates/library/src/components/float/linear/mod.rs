//! Dot products and products of a matrix with a vector, in the order of a
//! plain loop.
//!
//! In a format F, the dot product of `w` and `x`, both of length `n`, is
//! `sₙ`, where `s₀ = +0` and `sᵢ = round(sᵢ₋₁ + round(wᵢ · xᵢ))` for `i`
//! from 1 to `n` in increasing order, every `round` being IEEE 754's
//! rounding to the nearest, ties to even, in F. There is no fused
//! multiply-add, no reassociation and no wider sum, and the dot product of
//! two empty vectors is `+0`. The product of a matrix `W` with a vector `x`
//! is the vector whose `i`-th entry is the dot product of row `i` of `W`,
//! as `w`, with `x`. This is [`Floating::dot`], and a native loop that
//! starts at zero and adds `w[i] * x[i]` in order, compiled without
//! contracting the two operations into one.
//!
//! A multiplication prepares its left operand once and reads the right one
//! by its bits (see [`arithmetic`](super::arithmetic)), so the operand used
//! most is the one prepared: `float_matrix_apply format m x` prepares every
//! entry of `x` once for all the rows of `m`, and `float_vector_dot format
//! w`, applied once and kept, has prepared every entry of `w` for every
//! vector it is given. Products of floats are the same either way round,
//! so this changes no result.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Floating;
use crate::reference::native::ternary;
use crate::typed::{Float, FloatFormat, Function3, Matrix, Vector};

component_group! {
    /// Dot products and products of matrices with vectors.
    pub struct FloatLinear {
        family: "float",
        group: "linear",
        names: Naming::Prefixed(&["float"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The dot product of two vectors, summed from +0 in index order.
    vector_dot[P = 24, W = 8, N = 3] = "float_vector_dot":
        Function3<FloatFormat<P, W>, Vector<Float<P, W>, N>, Vector<Float<P, W>, N>, Float<P, W>>
        => ternary(|(): (), left: [Floating<P, W>; N], right: [Floating<P, W>; N]| {
            Floating::dot(&left, &right)
        });

    /// A matrix times a vector: the dot product of every row with it.
    matrix_apply[P = 24, W = 8, M = 2, N = 3] = "float_matrix_apply":
        Function3<
            FloatFormat<P, W>,
            Matrix<Float<P, W>, M, N>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, M>,
        >
        => ternary(|(): (), matrix: [[Floating<P, W>; N]; M], vector: [Floating<P, W>; N]| {
            matrix.map(|row| Floating::dot(&row, &vector))
        });
}
