//! Helpers shared by the tests of this crate.

use lambda_reduce::Fuel;
use proptest::test_runner::TestCaseError;

use crate::encoding::Encoding;
use crate::library::Library;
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
