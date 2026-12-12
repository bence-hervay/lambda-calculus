//! Comparisons of floats, and the smaller and the larger of two.
//!
//! The comparisons of IEEE 754 (clause 5.11) answer with a boolean: the two
//! zeros are equal and the NaN is unordered, so that every one of them is
//! false where either side is the NaN. The total order (clause 5.10)
//! answers with a [comparison](crate::components::logic::comparison): −∞,
//! the negative numbers, −0, +0, the positive numbers, +∞, and the NaN
//! above them all. None of them takes a format.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Floating;
use crate::reference::native::binary;
use crate::typed::{Boolean, Comparison, Float, Function2};

component_group! {
    /// Comparisons, the smaller and the larger.
    pub struct FloatComparisons {
        family: "float",
        group: "comparison",
        names: Naming::Prefixed(&["float"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `x < y`, false if either is the NaN.
    less[P = 24, W = 8] = "float_less": Function2<Float<P, W>, Float<P, W>, Boolean>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| {
            left.compare(right) == Some(std::cmp::Ordering::Less)
        });

    /// `x ≤ y`, false if either is the NaN.
    less_or_equal[P = 24, W = 8] = "float_less_or_equal":
        Function2<Float<P, W>, Float<P, W>, Boolean>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| {
            left.compare(right).is_some_and(std::cmp::Ordering::is_le)
        });

    /// `x = y`, with `−0 = +0`, false if either is the NaN.
    equal[P = 24, W = 8] = "float_equal": Function2<Float<P, W>, Float<P, W>, Boolean>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| {
            left.compare(right) == Some(std::cmp::Ordering::Equal)
        });

    /// Whether either is the NaN.
    unordered[P = 24, W = 8] = "float_unordered": Function2<Float<P, W>, Float<P, W>, Boolean>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| left.compare(right).is_none());

    /// The comparison in the total order.
    compare_total[P = 24, W = 8] = "float_compare_total":
        Function2<Float<P, W>, Float<P, W>, Comparison>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| left.total_compare(right));

    /// The smaller, the NaN if either is, −0 below +0.
    minimum[P = 24, W = 8] = "float_minimum": Function2<Float<P, W>, Float<P, W>, Float<P, W>>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| left.minimum(right));

    /// The larger, the NaN if either is, +0 above −0.
    maximum[P = 24, W = 8] = "float_maximum": Function2<Float<P, W>, Float<P, W>, Float<P, W>>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| left.maximum(right));

    /// The smaller, the number if only one is a number, −0 below +0.
    minimum_number[P = 24, W = 8] = "float_minimum_number":
        Function2<Float<P, W>, Float<P, W>, Float<P, W>>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| left.minimum_number(right));

    /// The larger, the number if only one is a number, +0 above −0.
    maximum_number[P = 24, W = 8] = "float_maximum_number":
        Function2<Float<P, W>, Float<P, W>, Float<P, W>>
        => binary(|left: Floating<P, W>, right: Floating<P, W>| left.maximum_number(right));
}
