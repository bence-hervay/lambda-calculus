//! What the tests of the integers and of what is built on them have in
//! common.

use proptest::prelude::*;

use crate::components::natural::testing::wide_numbers;
use crate::number::Integer;

/// Integers of every length up to 160 bits, of either sign.
pub(crate) fn wide_integers() -> impl Strategy<Value = Integer> {
    (wide_numbers(), any::<bool>())
        .prop_map(|(magnitude, negative)| Integer::from_sign_and_magnitude(negative, magnitude))
}
