//! The statements the components of the group are checked with.
//!
//! The samples of a statement are constant functions, after which nothing
//! that comes before matters; the checks hand the components statements
//! from the library whose order shows in the result.

use super::as_statement;
use crate::components::control::iteration::checks::{BinaryCondition, finite_loops};
use crate::components::{BinaryNumerals, ComponentGroup};
use crate::library::{Library, LoadError};
use crate::reference::Specified;
use crate::typed::control::Statement;
use crate::typed::number::Binary;

/// The arguments a check supplies, one tuple for each application, or why
/// the library could not supply them.
type Supply<Arguments> = Result<Vec<Arguments>, LoadError>;

/// A statement on binary numerals.
type BinaryStatement = Specified<Statement<Binary>>;

/// Statements whose results tell which ran and in what order: the
/// successor, doubling and halving.
pub(super) fn statements(library: &Library) -> Result<Vec<BinaryStatement>, LoadError> {
    let numerals = BinaryNumerals::bind(library)?;
    Ok([numerals.successor(), numerals.double(), numerals.halve()]
        .iter()
        .map(as_statement)
        .collect())
}

/// Every ordered pair of those statements.
pub(super) fn statement_pairs(library: &mut Library) -> Supply<(BinaryStatement, BinaryStatement)> {
    let statements = statements(library)?;
    Ok(statements
        .iter()
        .flat_map(|first| statements.iter().map(move |second| (first.clone(), second.clone())))
        .collect())
}

/// The conditions a choice is checked with: whether the state is odd, and
/// whether it is zero.
fn conditions(library: &Library) -> Result<[BinaryCondition; 2], LoadError> {
    let numerals = BinaryNumerals::bind(library)?;
    Ok([numerals.is_odd(), numerals.is_zero()])
}

/// Every condition with every ordered pair of different statements.
pub(super) fn choices(
    library: &mut Library,
) -> Supply<(BinaryCondition, BinaryStatement, BinaryStatement)> {
    let conditions = conditions(library)?;
    let pairs = statement_pairs(library)?;
    Ok(conditions
        .iter()
        .flat_map(|condition| {
            pairs
                .iter()
                .filter(|(then, otherwise)| then.term() != otherwise.term())
                .map(move |(then, otherwise)| (condition.clone(), then.clone(), otherwise.clone()))
        })
        .collect())
}

/// The conditions and bodies of loops that end on every sample.
pub(super) fn loops(library: &mut Library) -> Supply<(BinaryCondition, BinaryStatement)> {
    Ok(finite_loops(library)?
        .into_iter()
        .map(|(condition, step)| (condition, as_statement(&step)))
        .collect())
}
