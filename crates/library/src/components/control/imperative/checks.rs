//! The operations, expressions and setters the components of the group are
//! checked with, on binary numerals standing for the store.
//!
//! The samples of a function are constant functions, which would not show
//! whether an operation is handed its arguments in order; the checks hand
//! the components functions from the library that do.

use crate::components::{BinaryArithmetic, BinaryNumerals, ComponentGroup, Forces};
use crate::library::{Library, LoadError};
use crate::reference::Specified;
use crate::typed::control::Force;
use crate::typed::number::Binary;
use crate::typed::{Function, Function2};

/// The arguments a check supplies, one tuple for each application, or why
/// the library could not supply them.
type Supply<Arguments> = Result<Vec<Arguments>, LoadError>;

/// A function of a binary numeral.
type Unary = Specified<Function<Binary, Binary>>;

/// A function of two binary numerals.
type Binary2 = Specified<Function2<Binary, Binary, Binary>>;

/// Functions of one numeral whose results tell them apart: the successor,
/// doubling and halving.
fn unary(library: &Library) -> Result<[Unary; 3], LoadError> {
    let numerals = BinaryNumerals::bind(library)?;
    Ok([numerals.successor(), numerals.double(), numerals.halve()])
}

/// Subtraction, which shows the order of its arguments, and addition.
fn binary(library: &Library) -> Result<[Binary2; 2], LoadError> {
    Ok([BinaryArithmetic::bind(library)?.subtract(), BinaryNumerals::bind(library)?.add()])
}

/// Every operation of one numeral with every expression.
pub(super) fn applications(library: &mut Library) -> Supply<(Unary, Unary)> {
    let functions = unary(library)?;
    Ok(functions
        .iter()
        .flat_map(|operation| functions.iter().map(move |a| (operation.clone(), a.clone())))
        .collect())
}

/// Every operation of two numerals with every two different expressions.
pub(super) fn binary_applications(library: &mut Library) -> Supply<(Binary2, Unary, Unary)> {
    let functions = unary(library)?;
    let operations = binary(library)?;
    let mut supply = Vec::new();
    for operation in &operations {
        for a in &functions {
            for b in functions.iter().filter(|b| b.term() != a.term()) {
                supply.push((operation.clone(), a.clone(), b.clone()));
            }
        }
    }
    Ok(supply)
}

/// Every setter, a function of a value and the store, with every
/// expression.
pub(super) fn assignments(library: &mut Library) -> Supply<(Binary2, Unary)> {
    let functions = unary(library)?;
    let setters = binary(library)?;
    Ok(setters
        .iter()
        .flat_map(|set| functions.iter().map(move |expression| (set.clone(), expression.clone())))
        .collect())
}

/// The same, with the force of a numeral.
pub(super) fn strict_assignments(
    library: &mut Library,
) -> Supply<(Specified<Force<Binary>>, Binary2, Unary)> {
    let force = Forces::bind(library)?.binary();
    Ok(assignments(library)?
        .into_iter()
        .map(|(set, expression)| (force.clone(), set, expression))
        .collect())
}
