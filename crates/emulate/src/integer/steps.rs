//! How the integer pass has its steps computed: natively, or by a runner
//! that reduces some of them as terms.

use super::arithmetic::{reciprocal, square_root};
use super::error::IntegerError;
use crate::journal::ModelPart;
use crate::staged::Step;

/// The rows of a matrix, row after row, every row `columns` long: weights
/// of a model, or activations a pass has cached.
#[derive(Clone, Copy, Debug)]
pub enum Rows<'a> {
    /// Quantised weights of a part of the model.
    Weights {
        /// Which part.
        part: ModelPart,
        /// The weights.
        entries: &'a [i32],
    },
    /// Activations: keys, or values turned on their side.
    Activations(&'a [i64]),
}

impl Rows<'_> {
    /// How many entries there are.
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::Weights { entries, .. } => entries.len(),
            Self::Activations(entries) => entries.len(),
        }
    }

    /// Whether there are none.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// The entry at `index`.
    #[must_use]
    pub fn get(self, index: usize) -> i64 {
        match self {
            Self::Weights { entries, .. } => i64::from(entries[index]),
            Self::Activations(entries) => entries[index],
        }
    }
}

/// An exact product of a matrix and a vector: what the pass asks for,
/// and what a term of the library computes.
#[derive(Clone, Copy, Debug)]
pub struct Product<'a> {
    /// Which step of the pass it is.
    pub step: Step,
    /// The matrix, row after row.
    pub rows: Rows<'a>,
    /// The length of a row, which is the length of the vector.
    pub columns: usize,
    /// The vector.
    pub input: &'a [i64],
}

impl Product<'_> {
    /// How many rows the matrix has: none if its rows are empty.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.rows.len().checked_div(self.columns).unwrap_or(0)
    }

    /// `Σ_j rows[i][j] · input[j]` for every row `i`, exactly: the native
    /// meaning of the product.
    #[must_use]
    pub fn native(&self) -> Vec<i128> {
        (0..self.row_count())
            .map(|row| {
                let mut sum = 0_i128;
                for (column, &x) in self.input.iter().enumerate() {
                    sum += i128::from(self.rows.get(row * self.columns + column)) * i128::from(x);
                }
                sum
            })
            .collect()
    }
}

/// Computes the steps of an integer pass: the exact products of matrices
/// and vectors, the square roots and the reciprocals, which have terms,
/// and every other step natively.
pub trait Steps {
    /// What can go wrong, a step of the pass itself included.
    type Error: From<IntegerError>;

    /// The exact product, into `output`, one entry a row.
    ///
    /// # Errors
    ///
    /// Fails as the computer of the steps may.
    fn product(&mut self, product: Product<'_>, output: &mut Vec<i128>) -> Result<(), Self::Error>;

    /// `⌊√value⌋`, as [`square_root`](super::square_root): a step of
    /// [`Step::SquareRoot`].
    ///
    /// # Errors
    ///
    /// Fails as the computer of the steps may.
    fn square_root(&mut self, value: u128) -> Result<u128, Self::Error>;

    /// `2^bits / divisor` rounded, a half up, as
    /// [`reciprocal`](super::reciprocal): a step of [`Step::Reciprocal`].
    ///
    /// # Errors
    ///
    /// Fails as the computer of the steps may.
    fn reciprocal(&mut self, divisor: u128, bits: u32) -> Result<u128, Self::Error>;

    /// `compute`, natively: a step of kind `step` that is `operations`
    /// scalar operations as the definition writes it (every
    /// multiplication, addition, subtraction, division, shift, comparison,
    /// square root, reciprocal, elementary function and table lookup, and
    /// every entry read from a table), counted from the sizes alone.
    fn native<R>(&mut self, step: Step, operations: u64, compute: impl FnOnce() -> R) -> R;
}

/// Every step natively, and nothing counted: the integer definition run
/// as fast as the host runs it.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeSteps;

impl Steps for NativeSteps {
    type Error = IntegerError;

    fn product(
        &mut self,
        product: Product<'_>,
        output: &mut Vec<i128>,
    ) -> Result<(), IntegerError> {
        output.clear();
        output.extend(product.native());
        Ok(())
    }

    fn square_root(&mut self, value: u128) -> Result<u128, IntegerError> {
        Ok(square_root(value))
    }

    fn reciprocal(&mut self, divisor: u128, bits: u32) -> Result<u128, IntegerError> {
        Ok(reciprocal(divisor, bits))
    }

    fn native<R>(&mut self, _step: Step, _operations: u64, compute: impl FnOnce() -> R) -> R {
        compute()
    }
}
