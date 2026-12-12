//! Composite examples: programs that use several encodings at once.
//!
//! Each program exists for both kinds of numeral, so that the two can be
//! compared on something larger than a single operation: the factorial
//! (booleans, numerals, recursion) and the dot product of two vectors
//! (lists, numerals, recursion), which is a first small step towards linear
//! algebra.

#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Natural;
use crate::reference::native::{binary, unary};
use crate::typed::number::Binary;
use crate::typed::{Church, Function, Function2, List};

component_group! {
    /// Factorials and dot products in both numeral systems.
    pub struct Composites {
        family: "composite",
        group: "numeric",
        names: Naming::Prefixed(&["church", "binary"]),
        definitions: include_str!("definitions.lam"),
    }

    /// The factorial of a Church numeral.
    church_factorial = "church_factorial": Function<Church, Church> => unary(
        |number: u64| (1..=number).try_fold(1_u64, u64::checked_mul),
    );

    /// The factorial of a binary numeral.
    binary_factorial = "binary_factorial": Function<Binary, Binary> => unary(factorial);

    /// The dot product of two lists of Church numerals: the sum of the
    /// products of the elements at the same position.
    church_dot_product = "church_dot_product": Function2<List<Church>, List<Church>, Church>
        => binary(|left: Vec<u64>, right: Vec<u64>| {
            left.into_iter().zip(right).try_fold(0_u64, |sum, (x, y)| {
                x.checked_mul(y).and_then(|product| sum.checked_add(product))
            })
        });

    /// The dot product of two lists of binary numerals.
    binary_dot_product = "binary_dot_product": Function2<List<Binary>, List<Binary>, Binary>
        => binary(|left: Vec<Natural>, right: Vec<Natural>| {
            left.into_iter().zip(right).map(|(x, y)| x * y).sum::<Natural>()
        });
}

/// The factorial of a natural number, however large. The number itself
/// must fit a machine word; nobody waits for the factorial of one that
/// does not.
fn factorial(number: Natural) -> Option<Natural> {
    let number = u64::try_from(&number).ok()?;
    Some((1..=number).map(Natural::from).product())
}
