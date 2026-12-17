//! Helpers shared by the tests of this crate.

use lambda_reduce::Fuel;
use proptest::test_runner::TestCaseError;

use crate::cost::{MeasureOptions, measure_with};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;

/// The fuel of one evaluation in a test: generous for every legitimate
/// workload, and small enough that a definition that loops fails at once.
pub(crate) const FUEL: Fuel = Fuel::steps(2_000_000);

/// Panics unless `specified` reduces to its reference.
#[track_caller]
pub(crate) fn assert_agrees<T: Encoding>(library: &mut Library, specified: &Specified<T>) {
    if let Err(disagreement) = specified.check(library, FUEL) {
        panic!("{}", disagreement.render(library));
    }
}

/// Fails the current property-test case unless `specified` reduces to its
/// reference.
pub(crate) fn agrees<T: Encoding>(
    library: &mut Library,
    specified: &Specified<T>,
) -> Result<(), TestCaseError> {
    specified
        .check(library, FUEL)
        .map_err(|disagreement| TestCaseError::fail(disagreement.render(library)))
}

/// The beta-steps the default machine takes to evaluate `term`.
#[track_caller]
pub(crate) fn beta_steps(library: &Library, term: lambda_term::TermId) -> u64 {
    measure_with(library.store(), term, FUEL, MeasureOptions::MACHINE_ONLY)
        .unwrap_or_else(|error| panic!("{error}"))
        .machine
        .beta_steps
}

/// Machine numbers as numbers of any size, for a list of binary numerals.
pub(crate) fn naturals(numbers: impl IntoIterator<Item = u64>) -> Vec<Natural> {
    numbers.into_iter().map(Natural::from).collect()
}

/// Contracts the outermost redex of a linked term once for every
/// definition it binds: what [`Library::link`] promises to be the term that
/// was linked.
pub(crate) fn unlink(library: &mut Library, linked: crate::library::Linked) -> lambda_term::TermId {
    use lambda_term::Node;
    use lambda_term::operations::Instantiator;

    let mut instantiator = Instantiator::new();
    let mut term = linked.term;
    for binding in 0..linked.bindings {
        let Node::App(function, argument) = library.store().node(term) else {
            panic!("binding {binding} of a linked term is not an application");
        };
        let Node::Abs(body) = library.store().node(function) else {
            panic!("binding {binding} of a linked term does not bind");
        };
        term = instantiator
            .instantiate(library.store_mut(), body, argument)
            .unwrap_or_else(|error| panic!("binding {binding} of a linked term: {error}"))
            .term;
    }
    term
}
