//! A held matrix in a form applied to a vector a row at a time, by a
//! native definition: one preparation of the vector, every row made once
//! and applied to it.

use super::argument::AppliedRow;
use crate::components::integer::accumulator::{ProductForm, WeightRow};
use crate::evaluation::{
    AppliedBy, AppliedValue, Component, Evaluator, Held, Passed, Rows, SharedValue, TermCell,
};
use crate::number::Integer;
use crate::typed::{List, Signed};

/// The definition that makes a [`TaggedRow`] into its form's row.
const ROW_FORMED: &str = "integer_matrix_row_formed";

/// `integer_matrix_row_apply r p`: a row of a matrix held in a form, a
/// [`TaggedRow`](super::TaggedRow) made by `integer_matrix_row_formed`,
/// applied to a vector prepared by the form's preparation: the row's dot
/// product with the vector.
pub struct RowApply;

impl Component for RowApply {
    const NAME: &'static str = "integer_matrix_row_apply";
    type Arguments = (AppliedRow, AppliedBy<List<Signed>>);
    type Result = Signed;

    fn native<E: Evaluator>(
        _: &mut E,
        (row, vector): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        Ok(row.value().dot(vector.value()))
    }
}

/// The product of `matrix`, a held matrix whose rows are held for `form`,
/// with `vector`, a [`RowApply`] a row: the vector prepared once by the
/// form's preparation and held as long as this call, and every row made
/// by its form's row and kept as long as the matrix keeps its rows.
///
/// # Errors
///
/// Whatever an application of [`RowApply`] fails with.
///
/// # Panics
///
/// Panics if a row of the matrix is held for another form.
pub fn apply_by_rows<E: Evaluator, T: Rows<Row = WeightRow>>(
    evaluator: &mut E,
    matrix: &Held<T>,
    form: ProductForm,
    vector: &[Integer],
) -> Result<Vec<Integer>, E::Error> {
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let vector = vector.to_vec();
    let vector =
        AppliedValue::new(form.preparation(), SharedValue::new(&vector, &value), &prepared);
    (0..matrix.value().count())
        .map(|row| {
            let row = matrix.row(row);
            assert_eq!(row.value().form(), form, "a row held for the matrix's form");
            evaluator.apply::<RowApply>((row.applied(ROW_FORMED), vector))
        })
        .collect()
}
