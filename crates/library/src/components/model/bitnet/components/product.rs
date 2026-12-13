//! The product of ternary rows with a vector of integers, in the two
//! pieces a linear map is written against: the vector prepared once for
//! every row, and a row on the prepared vector.
//!
//! This is the plain product, and the specification of any other: every
//! activation prepared by the accumulator (`accumulator_prepare`), and
//! every weight of a row, a [`SignedTrits`] list, added or taken away or
//! passed over, one weight after the other. A faster product brings its own
//! two pieces and its own encoding of a row, and the linear map takes them
//! in place of these.
//!
//! [`SignedTrits`]: super::super::SignedTrits

use crate::components::model::bitnet::matrix::{TernaryRow, Trit};
use crate::components::model::bitnet::types::SignedTrits;
use crate::evaluation::{Component, Evaluator, Passed, Preparation, PreparedBy, Shared};
use crate::number::Integer;
use crate::typed::{List, Signed};

/// `model_bitnet_prepare_ternary v`: the integers `v`, each prepared to be
/// added into the accumulators of every row that reads it.
pub struct PrepareTernary;

impl Preparation for PrepareTernary {
    const NAME: &'static str = "model_bitnet_prepare_ternary";
    type Input = List<Signed>;
}

/// `model_bitnet_ternary_row p row`: `Σ row_i · v_i` for the vector `v`
/// that `p` prepares, over the positions both have.
pub struct TernaryRowProduct;

impl Component for TernaryRowProduct {
    const NAME: &'static str = "model_bitnet_ternary_row";
    type Arguments = (PreparedBy<PrepareTernary>, Shared<SignedTrits>);
    type Result = Signed;

    fn native<E: Evaluator>(
        _: &mut E,
        (activations, row): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        Ok(ternary_sum(activations.value(), row.value()))
    }
}

/// `Σ row_i · activations_i` over the positions both have.
pub(in crate::components::model::bitnet) fn ternary_sum(
    activations: &[Integer],
    row: &TernaryRow,
) -> Integer {
    row.iter().zip(activations).fold(Integer::from(0), |sum, (weight, activation)| match weight {
        Trit::Positive => sum + activation,
        Trit::Zero => sum,
        Trit::Negative => sum - activation,
    })
}
