//! A row of a matrix held in a form, its weights kept as compactly as they
//! fit.

use std::collections::HashMap;

use lambda_term::TermStore;

use super::form::{ProductForm, WeightTooWide};
use super::machine::{Summation, machine_dot};
use crate::evaluation::Letters;
use crate::number::{CompactIntegers, Integer};
use crate::typed::{FormedRow, FormedWeight, Typed};

/// A row of integer weights held for a [form](ProductForm) of the product:
/// the form, and the weights in the narrowest of sixteen bits, thirty-two
/// bits or integers that holds every one of them. A
/// [`FormedMatrix`](super::FormedMatrix) keeps its rows so and hands them
/// out as they are, a held matrix passes them one at a time, and a row's
/// term ([`encode`](Self::encode)) is its weights in the form's own
/// encoding.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct WeightRow {
    form: ProductForm,
    weights: CompactIntegers,
    /// The bits of the largest magnitude of a weight, which bound its
    /// products' sums.
    bits: u64,
}

impl WeightRow {
    /// `weights` held for `form`, as row `row` of a matrix.
    ///
    /// # Errors
    ///
    /// Fails with the first weight that is wider than the form's
    /// [maximum](ProductForm::maximum_weight).
    pub(crate) fn new(
        form: ProductForm,
        row: usize,
        weights: &[Integer],
    ) -> Result<Self, WeightTooWide> {
        if let Some(maximum) = form.maximum_weight()
            && let Some(column) = weights.iter().position(|weight| weight.magnitude() > maximum)
        {
            let weight = weights[column].clone();
            return Err(WeightTooWide { form, row, column, weight, maximum });
        }
        Ok(Self::held(form, CompactIntegers::new(weights)))
    }

    /// `weights`, given as machine integers, held for `form` as row `row`
    /// of a matrix, with no [`Integer`] made for a weight that fits
    /// thirty-two bits.
    ///
    /// # Errors
    ///
    /// Fails with the first weight that is wider than the form's
    /// [maximum](ProductForm::maximum_weight).
    pub(crate) fn from_small<T: Copy + Into<i64>>(
        form: ProductForm,
        row: usize,
        weights: &[T],
    ) -> Result<Self, WeightTooWide> {
        if let Some(maximum) = form.maximum_weight() {
            // A maximum past 64 bits holds every machine integer.
            let limit = u64::try_from(&maximum).unwrap_or(u64::MAX);
            if let Some(column) =
                weights.iter().position(|&weight| weight.into().unsigned_abs() > limit)
            {
                let weight = Integer::from(weights[column].into());
                return Err(WeightTooWide { form, row, column, weight, maximum });
            }
        }
        Ok(Self::held(form, CompactIntegers::from_small(weights)))
    }

    /// `weights`, held for `form`.
    fn held(form: ProductForm, weights: CompactIntegers) -> Self {
        let bits = weights.magnitude_bits();
        Self { form, weights, bits }
    }

    /// The form the row is held for.
    #[must_use]
    pub const fn form(&self) -> ProductForm {
        self.form
    }

    /// The number of weights.
    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether the row has no weight.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The weights, as integers.
    #[must_use]
    pub fn integers(&self) -> Vec<Integer> {
        self.weights.integers()
    }

    /// The bytes its weights take on the heap: two a weight where every
    /// one fits sixteen bits.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.weights.heap_bytes()
    }

    /// The dot product with `vector`, exactly: as long as the shorter of
    /// the two, as in every form. It is summed in 64 or 128 bits where the
    /// widths of the weights, of the vector's entries and of the length
    /// bound the sum within them, and on integers otherwise; the integer
    /// is the same.
    #[must_use]
    pub fn dot(&self, vector: &[Integer]) -> Integer {
        self.summed(vector).1
    }

    /// The dot product with `vector`, and what it was summed in.
    pub(crate) fn summed(&self, vector: &[Integer]) -> (Summation, Integer) {
        let bits = u32::try_from(self.bits).unwrap_or(u32::MAX);
        let (summation, sum) = match &self.weights {
            CompactIntegers::Narrow(weights) => machine_dot(weights, bits, vector),
            CompactIntegers::Wide(weights) => machine_dot(weights, bits, vector),
            CompactIntegers::Integers(_) => (Summation::Integers, None),
        };
        (summation, sum.unwrap_or_else(|| self.integer_dot(vector)))
    }

    /// The dot product with `vector`, summed on integers.
    pub(crate) fn integer_dot(&self, vector: &[Integer]) -> Integer {
        match &self.weights {
            CompactIntegers::Narrow(weights) => {
                weights.iter().zip(vector).map(|(&w, x)| Integer::from(i64::from(w)) * x).sum()
            }
            CompactIntegers::Wide(weights) => {
                weights.iter().zip(vector).map(|(&w, x)| Integer::from(i64::from(w)) * x).sum()
            }
            CompactIntegers::Integers(weights) => {
                weights.iter().zip(vector).map(|(w, x)| w * x).sum()
            }
        }
    }

    /// The row in the form's own encoding ([`ProductForm::encode_row`]),
    /// in `store`: each distinct weight written once
    /// ([`ProductForm::encode_weight`]), and the row of them
    /// ([`ProductForm::row_of_weights`]).
    #[must_use]
    pub fn encode(&self, store: &mut TermStore) -> Typed<FormedRow> {
        let form = self.form;
        let encoded: Vec<Typed<FormedWeight>> = match &self.weights {
            CompactIntegers::Narrow(weights) => {
                over_small(form, weights.iter().map(|&w| i32::from(w)), store)
            }
            CompactIntegers::Wide(weights) => over_small(form, weights.iter().copied(), store),
            CompactIntegers::Integers(weights) => {
                let mut written: HashMap<&Integer, Typed<FormedWeight>> = HashMap::new();
                weights
                    .iter()
                    .map(|weight| {
                        *written.entry(weight).or_insert_with(|| form.encode_weight(weight, store))
                    })
                    .collect()
            }
        };
        form.row_of_weights(&encoded, store)
    }
}

impl WeightRow {
    /// [`encode`](Self::encode), every weight's term found in `letters`,
    /// or built and remembered there: a row over a store that holds its
    /// weights adds its spine and costs a lookup a weight.
    pub(crate) fn encode_over(
        &self,
        store: &mut TermStore,
        letters: &mut Letters,
    ) -> Typed<FormedRow> {
        let form = self.form;
        let kind = form_kind(form);
        let mut letter = |weight: i64, store: &mut TermStore| {
            Typed::assume(letters.term(store, kind, weight, |store| {
                form.encode_weight(&Integer::from(weight), store).term()
            }))
        };
        let encoded: Vec<Typed<FormedWeight>> = match &self.weights {
            CompactIntegers::Narrow(weights) => {
                weights.iter().map(|&w| letter(i64::from(w), store)).collect()
            }
            CompactIntegers::Wide(weights) => {
                weights.iter().map(|&w| letter(i64::from(w), store)).collect()
            }
            CompactIntegers::Integers(_) => return self.encode(store),
        };
        form.row_of_weights(&encoded, store)
    }
}

/// The kind of the weights' terms of `form` among the letters of a store:
/// its position in [`ProductForm::ALL`].
fn form_kind(form: ProductForm) -> u64 {
    let position = ProductForm::ALL.iter().position(|&listed| listed == form);
    position.expect("every form is listed in ProductForm::ALL") as u64
}

/// The encodings of `weights` in `form`, each distinct weight written once.
fn over_small(
    form: ProductForm,
    weights: impl Iterator<Item = i32>,
    store: &mut TermStore,
) -> Vec<Typed<FormedWeight>> {
    let mut written: HashMap<i32, Typed<FormedWeight>> = HashMap::new();
    weights
        .map(|weight| {
            *written
                .entry(weight)
                .or_insert_with(|| form.encode_weight(&Integer::from(i64::from(weight)), store))
        })
        .collect()
}
