//! The first pass's weights: every row of the embedding as integers at a
//! scale of its own, and those integers held in a form of the integer
//! product.

use std::borrow::Cow;

use super::super::embedding::{Bfloat16, Embedding};
use crate::evaluation::Rows;
use crate::number::{Integer, Natural};
use crate::{ProductForm, WeightRow, WeightTooWide};

/// `2^exponent` in binary64, exactly, for an exponent of a normal number.
pub(super) fn power_of_two(exponent: i32) -> f64 {
    assert!((-1022..=1023).contains(&exponent), "2^{exponent} is a normal binary64");
    let biased = u64::try_from(exponent + 1023).expect("a normal exponent");
    f64::from_bits(biased << 52)
}

/// `⌊log₂ |x|⌋` of a binary64 number other than zero that is normal.
fn floor_log2(x: f64) -> i32 {
    let biased = i32::try_from((x.to_bits() >> 52) & 0x7ff).expect("eleven bits");
    biased - 1023
}

/// The integer nearest `weight / 2^scale`, a tie to the even one: exact,
/// since a bfloat16 is a binary64 and the quotient is a normal binary64
/// for every scale a row of bfloat16 can have.
fn rounded(weight: Bfloat16, scale: i32) -> i64 {
    let quotient = (weight.to_f64() * power_of_two(-scale)).round_ties_even();
    assert!(quotient.abs() < 2_f64.powi(62), "a weight past 62 bits at 2^{scale}");
    #[allow(clippy::cast_possible_truncation)]
    let integer = quotient as i64;
    integer
}

/// The least scale at which every weight of `row` rounds to an integer
/// below `2^width` in magnitude, or `None` if every weight is zero.
fn scale_of_width(row: &[Bfloat16], width: u32) -> Option<i32> {
    let largest = row.iter().map(|weight| weight.to_f64().abs()).fold(0.0, f64::max);
    if largest == 0.0 {
        return None;
    }
    let width = i32::try_from(width).expect("a width below 16");
    let scale = floor_log2(largest) + 1 - width;
    let reaches = row.iter().any(|&weight| rounded(weight, scale).unsigned_abs() >> width != 0);
    Some(if reaches { scale + 1 } else { scale })
}

/// A row of the embedding as the first pass holds it: every weight `w`
/// as the integer nearest `w / 2^scale`, at the least scale at which they
/// all take the width.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ScaledRow {
    weights: Box<[i16]>,
    scale: i32,
    magnitude: u64,
}

impl ScaledRow {
    /// The integers, in the order of the row.
    #[must_use]
    pub fn weights(&self) -> &[i16] {
        &self.weights
    }

    /// The scale: weight `i` stands for `weights[i] · 2^scale`.
    #[must_use]
    pub const fn scale(&self) -> i32 {
        self.scale
    }

    /// `R_t`, the sum of the integers' magnitudes.
    #[must_use]
    pub const fn magnitude(&self) -> u64 {
        self.magnitude
    }
}

/// Every row of an embedding as the first pass holds it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ScaledRows {
    rows: Vec<ScaledRow>,
    lowest: i32,
    largest_magnitude: u64,
}

impl ScaledRows {
    /// The rows of `embedding` as integers of `width` bits, from 1 to 15;
    /// a row of zeros at the least scale of the others.
    ///
    /// # Panics
    ///
    /// Panics unless `width` is from 1 to 15, which
    /// [`Classifier::new`](super::Classifier::new) checks.
    #[must_use]
    pub fn new(embedding: &Embedding, width: u32) -> Self {
        assert!((1..=15).contains(&width), "a width from 1 to 15 bits");
        // A row at a time, so that no more than one is widened at once; a
        // row of zeros is zeros at any scale and takes the least at the end.
        let mut scales = Vec::with_capacity(embedding.rows());
        let mut rows: Vec<ScaledRow> = (0..embedding.rows())
            .map(|token| {
                let row = embedding.row(token);
                let scale = scale_of_width(&row, width);
                scales.push(scale);
                let weights: Box<[i16]> = row
                    .iter()
                    .map(|&weight| {
                        let integer = scale.map_or(0, |scale| rounded(weight, scale));
                        i16::try_from(integer).expect("below 2^15 at its scale")
                    })
                    .collect();
                let magnitude = weights.iter().map(|weight| u64::from(weight.unsigned_abs())).sum();
                ScaledRow { weights, scale: scale.unwrap_or(0), magnitude }
            })
            .collect();
        let lowest = scales.iter().flatten().copied().min().unwrap_or(0);
        for (row, scale) in rows.iter_mut().zip(scales) {
            if scale.is_none() {
                row.scale = lowest;
            }
        }
        let largest_magnitude = rows.iter().map(ScaledRow::magnitude).max().unwrap_or(0);
        Self { rows, lowest, largest_magnitude }
    }

    /// The rows, one a token.
    #[must_use]
    pub fn rows(&self) -> &[ScaledRow] {
        &self.rows
    }

    /// `L`, the least scale of a row.
    #[must_use]
    pub const fn lowest_scale(&self) -> i32 {
        self.lowest
    }

    /// `R`, the largest `R_t`.
    #[must_use]
    pub const fn largest_magnitude(&self) -> u64 {
        self.largest_magnitude
    }
}

/// The first pass's integers held in a [form](ProductForm) of the integer
/// product: every row at sixteen bits, handed out a row at a time in the
/// form ([`Rows`]), made when it is asked for, so that the product takes
/// them as it takes any matrix held in a form and no more than a row of
/// them is ever an integer of the library at once.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FirstPassRows {
    form: ProductForm,
    rows: Vec<Box<[i16]>>,
}

impl FirstPassRows {
    /// The integers of `rows` held in `form`.
    ///
    /// # Errors
    ///
    /// Fails with the first weight, in the order of the rows, that is
    /// wider than the form's [maximum](ProductForm::maximum_weight).
    pub fn new(form: ProductForm, rows: &ScaledRows) -> Result<Self, WeightTooWide> {
        if let Some(maximum) = form.maximum_weight() {
            for (row, scaled) in rows.rows().iter().enumerate() {
                let wide = scaled.weights().iter().position(|weight| {
                    let magnitude = Natural::from(u64::from(weight.unsigned_abs()));
                    magnitude > maximum
                });
                if let Some(column) = wide {
                    let weight = Integer::from(i64::from(scaled.weights()[column]));
                    return Err(WeightTooWide { form, row, column, weight, maximum });
                }
            }
        }
        Ok(Self { form, rows: rows.rows().iter().map(|row| row.weights.clone()).collect() })
    }

    /// `rows`, held in `form` already, at sixteen bits; `None` if a weight
    /// takes more.
    pub(in crate::components::model::bitnet) fn from_integers(
        form: ProductForm,
        rows: &[WeightRow],
    ) -> Option<Self> {
        let rows = rows
            .iter()
            .map(|row| {
                row.integers()
                    .iter()
                    .map(|weight| i64::try_from(weight).ok()?.try_into().ok())
                    .collect()
            })
            .collect::<Option<_>>()?;
        Some(Self { form, rows })
    }

    /// The form the rows are held for.
    #[must_use]
    pub const fn form(&self) -> ProductForm {
        self.form
    }
}

impl Rows for FirstPassRows {
    type Row = WeightRow;

    fn count(&self) -> usize {
        self.rows.len()
    }

    /// Row `index` in the form, made from its integers.
    fn row(&self, index: usize) -> Cow<'_, WeightRow> {
        let integers: Vec<Integer> =
            self.rows[index].iter().map(|&weight| Integer::from(i64::from(weight))).collect();
        Cow::Owned(
            WeightRow::new(self.form, index, &integers)
                .unwrap_or_else(|_| unreachable!("the weights were checked against the form")),
        )
    }
}
