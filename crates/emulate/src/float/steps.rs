//! The steps of the float pass, for a caller to compute them as it
//! chooses: natively, or as terms.

use super::forward::ForwardError;
use super::operations::dot;
use crate::journal::ModelPart;
use crate::staged::Step;

/// A product of a matrix and a vector of the float pass: a weight matrix
/// and a stream, a head's keys and its query, or a head's values, column
/// by column, and its weights. Every entry is a dot product summed from
/// +0 in index order, a rounding after every multiplication and every
/// addition.
#[derive(Clone, Copy, Debug)]
pub struct FloatProduct<'a> {
    /// The kind of step.
    pub step: Step,
    /// The part of the model the matrix is, if it is weights.
    pub part: Option<ModelPart>,
    /// The matrix, row after row.
    pub rows: &'a [f32],
    /// The number of columns, which is the length of `input`.
    pub columns: usize,
    /// The vector.
    pub input: &'a [f32],
}

impl FloatProduct<'_> {
    /// How many rows the matrix has: none if its rows are empty.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.len().checked_div(self.columns).unwrap_or(0)
    }

    /// The product computed natively into `output`, one entry a row.
    pub fn native(&self, output: &mut [f32]) {
        if self.columns == 0 {
            output.fill(0.0);
            return;
        }
        for (entry, row) in output.iter_mut().zip(self.rows.chunks_exact(self.columns)) {
            *entry = dot(row, self.input);
        }
    }
}

/// How the float pass has its steps computed: its products of matrices
/// and vectors through [`product`](Self::product), and every other step,
/// under the name of its kind, through [`native`](Self::native).
pub trait FloatSteps {
    /// What can stop a step.
    type Error: From<ForwardError>;

    /// Writes the product into `output`, which has a place for every row.
    ///
    /// # Errors
    ///
    /// Fails if the product cannot be computed as the implementation
    /// computes it.
    fn product(&mut self, product: FloatProduct<'_>, output: &mut [f32])
    -> Result<(), Self::Error>;

    /// `compute`, natively: a step of kind `step` that is `operations`
    /// scalar operations as the definition writes it (every
    /// multiplication, addition, subtraction, division, shift, comparison,
    /// square root, reciprocal, elementary function and table lookup, and
    /// every entry read from a table), counted from the sizes alone.
    fn native<R>(&mut self, step: Step, operations: u64, compute: impl FnOnce() -> R) -> R;
}

/// Every step natively: the plain float pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct NativeFloatSteps;

impl FloatSteps for NativeFloatSteps {
    type Error = ForwardError;

    fn product(
        &mut self,
        product: FloatProduct<'_>,
        output: &mut [f32],
    ) -> Result<(), ForwardError> {
        product.native(output);
        Ok(())
    }

    fn native<R>(&mut self, _step: Step, _operations: u64, compute: impl FnOnce() -> R) -> R {
        compute()
    }
}
