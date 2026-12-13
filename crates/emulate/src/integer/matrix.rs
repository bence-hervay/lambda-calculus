//! A weight matrix of small integers, rescaled row by row.

use super::arithmetic::{Multiplier, rescale};
use super::error::{IntegerError, Quantity};
use crate::model::FloatMatrix;

/// A matrix of integers of at most `bits` bits each, with a multiplier for
/// every row: output `i` is `rescale(Σ_j w[i][j] · x[j], multiplier[i])`.
/// The weights take sixteen bits each where they have that few, as a
/// model's of twelve or fourteen bits do, and thirty-two otherwise.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IntegerMatrix {
    rows: usize,
    columns: usize,
    weights: Stored,
    multipliers: Vec<Multiplier>,
}

/// The weights of a matrix, row after row, as they are kept.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Stored {
    Narrow(Vec<i16>),
    Wide(Vec<i32>),
}

/// The weights of an [`IntegerMatrix`], row after row, in the width they
/// are kept in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MatrixWeights<'a> {
    /// Weights of at most sixteen bits.
    Narrow(&'a [i16]),
    /// Weights of more.
    Wide(&'a [i32]),
}

impl MatrixWeights<'_> {
    /// How many weights there are.
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::Narrow(weights) => weights.len(),
            Self::Wide(weights) => weights.len(),
        }
    }

    /// Whether there is no weight.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// The weight at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is past the last weight.
    #[must_use]
    pub fn get(self, index: usize) -> i32 {
        match self {
            Self::Narrow(weights) => i32::from(weights[index]),
            Self::Wide(weights) => weights[index],
        }
    }

    /// The bytes the weights take.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Narrow(weights) => size_of_val(weights),
            Self::Wide(weights) => size_of_val(weights),
        }
    }
}

/// How a float matrix becomes an integer one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Quantisation<'a> {
    /// Each column multiplied by its factor before anything else: the
    /// gains of a normalisation folded in.
    pub(super) columns: Option<&'a [f64]>,
    /// The bits of a weight, sign included.
    pub(super) bits: u32,
    /// What a row's step is multiplied by to make its multiplier: the
    /// ratio of the input's unit to the output's, and anything folded in.
    pub(super) factor: f64,
    /// The bits of a multiplier.
    pub(super) multiplier_bits: u32,
}

impl IntegerMatrix {
    /// `matrix` with its columns scaled, each row by its own step: the
    /// greatest magnitude of the row over `2^(bits − 1) − 1`, every weight
    /// its value over the step rounded to the nearest, a half away from
    /// zero. A row of zeros is zeros with the multiplier zero.
    ///
    /// # Panics
    ///
    /// Panics if `bits` is below 2 or above 31, or a column factor is
    /// missing.
    pub(super) fn quantise(matrix: &FloatMatrix, quantisation: Quantisation<'_>) -> Self {
        let Quantisation { columns, bits, factor, multiplier_bits } = quantisation;
        assert!((2..=31).contains(&bits), "weights of 2 to 31 bits");
        let levels = f64::from((1_u32 << (bits - 1)) - 1);
        let mut weights = Vec::with_capacity(matrix.entries().len());
        let mut multipliers = Vec::with_capacity(matrix.rows());
        let mut scaled = vec![0.0_f64; matrix.columns()];
        for row in matrix.row_slices() {
            for (column, (entry, weight)) in scaled.iter_mut().zip(row).enumerate() {
                let gain = columns.map_or(1.0, |columns| columns[column]);
                *entry = f64::from(*weight) * gain;
            }
            let greatest = scaled.iter().fold(0.0_f64, |greatest, entry| greatest.max(entry.abs()));
            if greatest == 0.0 {
                weights.extend(std::iter::repeat_n(0, row.len()));
                multipliers.push(Multiplier::default());
                continue;
            }
            let step = greatest / levels;
            weights.extend(scaled.iter().map(|entry| (entry / step).round() as i32));
            multipliers.push(Multiplier::of(step * factor, multiplier_bits));
        }
        let weights = if bits <= 16 {
            let narrow = |weight| i16::try_from(weight).expect("a weight of at most sixteen bits");
            Stored::Narrow(weights.into_iter().map(narrow).collect())
        } else {
            Stored::Wide(weights)
        };
        Self { rows: matrix.rows(), columns: matrix.columns(), weights, multipliers }
    }

    /// The number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Every weight, row after row.
    #[must_use]
    pub fn weights(&self) -> MatrixWeights<'_> {
        match &self.weights {
            Stored::Narrow(weights) => MatrixWeights::Narrow(weights.as_slice()),
            Stored::Wide(weights) => MatrixWeights::Wide(weights.as_slice()),
        }
    }

    /// Row `row`'s weights.
    #[must_use]
    pub fn row(&self, row: usize) -> Vec<i32> {
        let range = row * self.columns..(row + 1) * self.columns;
        match &self.weights {
            Stored::Narrow(weights) => {
                weights[range].iter().map(|&weight| i32::from(weight)).collect()
            }
            Stored::Wide(weights) => weights[range].to_vec(),
        }
    }

    /// The bytes the matrix keeps on the heap: its weights, two or four
    /// each, and its multipliers.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.weights().bytes() + size_of::<Multiplier>() * self.multipliers.capacity()
    }

    /// Row `row`'s multiplier.
    #[must_use]
    pub fn multiplier(&self, row: usize) -> Multiplier {
        self.multipliers[row]
    }

    /// The weights that are zero.
    #[must_use]
    pub fn zeros(&self) -> usize {
        match &self.weights {
            Stored::Narrow(weights) => weights.iter().filter(|&&weight| weight == 0).count(),
            Stored::Wide(weights) => weights.iter().filter(|&&weight| weight == 0).count(),
        }
    }

    /// The exact dot product of row `row` with `input`.
    #[must_use]
    pub fn dot(&self, row: usize, input: &[i64]) -> i128 {
        let range = row * self.columns..(row + 1) * self.columns;
        match &self.weights {
            Stored::Narrow(weights) => exact_dot(&weights[range], input),
            Stored::Wide(weights) => exact_dot(&weights[range], input),
        }
    }

    /// Every row's exact product, `products[i]`, rescaled by the row's
    /// multiplier into `output[i]`.
    ///
    /// # Errors
    ///
    /// Fails if an output does not fit an `i64`: `quantity` says which.
    pub fn rescale(
        &self,
        products: &[i128],
        output: &mut [i64],
        quantity: Quantity,
    ) -> Result<(), IntegerError> {
        debug_assert_eq!(products.len(), self.rows, "a product a row");
        for ((entry, &product), &multiplier) in
            output.iter_mut().zip(products).zip(&self.multipliers)
        {
            let value = rescale(product, multiplier);
            *entry = i64::try_from(value).map_err(|_| IntegerError::TooLarge { quantity })?;
        }
        Ok(())
    }

    /// Every row's dot product with `input`, rescaled by the row's
    /// multiplier.
    ///
    /// # Errors
    ///
    /// Fails if an output does not fit an `i64`: `quantity` says which.
    pub fn apply(
        &self,
        input: &[i64],
        output: &mut [i64],
        quantity: Quantity,
    ) -> Result<(), IntegerError> {
        debug_assert_eq!(input.len(), self.columns, "an input as long as a row");
        for (row, entry) in output.iter_mut().enumerate() {
            let value = rescale(self.dot(row, input), self.multipliers[row]);
            *entry = i64::try_from(value).map_err(|_| IntegerError::TooLarge { quantity })?;
        }
        Ok(())
    }
}

/// The exact dot product of `weights` with `input`.
fn exact_dot<W: Copy + Into<i128>>(weights: &[W], input: &[i64]) -> i128 {
    weights.iter().zip(input).map(|(&weight, &x)| weight.into() * i128::from(x)).sum()
}
