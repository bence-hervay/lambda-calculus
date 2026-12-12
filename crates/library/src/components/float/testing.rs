//! What the tests of the float family have in common.

use lambda_term::TermId;

use crate::StandardLibrary;
use crate::encoding::Encoding;
use crate::encoding::list::{CELL, CONSTRUCTORS, EMPTY};
use crate::library::Library;
use crate::number::Floating;
use crate::reference::Specified;
use crate::testing::FUEL;
use crate::typed::{Float, FloatFormat, Function3};

/// A binary32 number.
pub(crate) type Binary32 = Floating<24, 8>;

/// An operation on two binary32 numbers that takes the format first.
pub(crate) type Operation =
    Specified<Function3<FloatFormat<24, 8>, Float<24, 8>, Float<24, 8>, Float<24, 8>>>;

/// `operation float32 left right` reduced: what the term computes, what its
/// reference says, and the beta-steps it took.
pub(crate) fn evaluate(
    standard: &mut StandardLibrary,
    operation: &Operation,
    left: Binary32,
    right: Binary32,
) -> (Binary32, Binary32, u64) {
    let library = &mut standard.library;
    let store = library.store_mut();
    let format = Specified::value((), store);
    let applied = operation.apply(&format, store).apply_to(left, store).apply_to(right, store);
    let reference = *applied.reference().expect("a float operation always has a result");
    let normalized = library
        .normalize(applied.term().term(), FUEL)
        .unwrap_or_else(|error| panic!("{left:?}, {right:?}: {error:?}"));
    let computed = Float::<24, 8>::decode(library.store(), normalized.term)
        .unwrap_or_else(|error| panic!("{left:?}, {right:?}: {}", error.render(library.store())));
    (computed, reference, normalized.metrics.beta_steps)
}

/// The beta-steps of each term once what they share is worked out: those
/// of a list of `first` and the term, less those of `first` alone.
pub(crate) fn marginal_costs(library: &mut Library, first: TermId, terms: &[TermId]) -> Vec<u64> {
    let mut cost = |terms: &[TermId]| {
        let store = library.store_mut();
        let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
        for &term in terms {
            list = CONSTRUCTORS.construct(CELL, &[term, list], store);
        }
        library.normalize(list, FUEL).expect("the list has a normal form").metrics.beta_steps
    };
    let alone = cost(&[first]);
    terms.iter().map(|&term| cost(&[first, term]) - alone).collect()
}
