//! What the tests of the float family have in common.

use crate::StandardLibrary;
use crate::encoding::Encoding;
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
