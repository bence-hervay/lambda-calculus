//! Composite examples: programs that use several encodings at once.
//!
//! Each program exists for both kinds of numeral, so that the two can be
//! compared on something larger than a single operation: the factorial
//! (booleans, numerals, recursion) and the dot product of two vectors
//! (lists, numerals, recursion), which is a first small step towards linear
//! algebra.

#[cfg(test)]
mod tests;

use crate::components::group::component_group;
use crate::reference::native::{binary, exact, unary};
use crate::typed::{Binary, Church, Function, Function2, List};

component_group! {
    /// Factorials and dot products in both numeral systems.
    pub struct Composites: "composite" from "definitions.lam";

    /// The factorial of a Church numeral.
    church_factorial = "church_factorial": Function<Church, Church> => unary(factorial);

    /// The factorial of a binary numeral.
    binary_factorial = "binary_factorial": Function<Binary, Binary> => unary(factorial);

    /// The dot product of two lists of Church numerals: the sum of the
    /// products of the elements at the same position.
    church_dot_product = "church_dot_product": Function2<List<Church>, List<Church>, Church>
        => binary(dot_product);

    /// The dot product of two lists of binary numerals.
    binary_dot_product = "binary_dot_product": Function2<List<Binary>, List<Binary>, Binary>
        => binary(dot_product);
}

/// The exact factorial of a native number.
fn factorial(number: u64) -> u64 {
    exact((1..=number).try_fold(1_u64, u64::checked_mul))
}

/// The exact dot product of two native vectors, as long as the shorter one.
fn dot_product(left: Vec<u64>, right: Vec<u64>) -> u64 {
    exact(left.into_iter().zip(right).try_fold(0_u64, |sum, (x, y)| {
        x.checked_mul(y).and_then(|product| sum.checked_add(product))
    }))
}
