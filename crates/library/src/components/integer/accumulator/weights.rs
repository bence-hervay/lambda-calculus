//! A row of a matrix held in a form, its weights kept as compactly as they
//! fit.

use std::collections::HashMap;

use lambda_term::TermStore;

use super::form::{ProductForm, WeightTooWide};
use crate::evaluation::Letters;
use crate::number::Integer;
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
    weights: Weights,
}

/// The weights of a row, in the narrowest type that holds them all.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Weights {
    Narrow(Box<[i16]>),
    Wide(Box<[i32]>),
    Integers(Box<[Integer]>),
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
        let narrow: Option<Box<[i16]>> = weights.iter().map(small).collect();
        let weights = match narrow {
            Some(narrow) => Weights::Narrow(narrow),
            None => match weights.iter().map(small).collect::<Option<Box<[i32]>>>() {
                Some(wide) => Weights::Wide(wide),
                None => Weights::Integers(weights.into()),
            },
        };
        Ok(Self { form, weights })
    }

    /// The form the row is held for.
    #[must_use]
    pub const fn form(&self) -> ProductForm {
        self.form
    }

    /// The number of weights.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.weights {
            Weights::Narrow(weights) => weights.len(),
            Weights::Wide(weights) => weights.len(),
            Weights::Integers(weights) => weights.len(),
        }
    }

    /// Whether the row has no weight.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The weights, as integers.
    #[must_use]
    pub fn integers(&self) -> Vec<Integer> {
        match &self.weights {
            Weights::Narrow(weights) => {
                weights.iter().map(|&w| Integer::from(i64::from(w))).collect()
            }
            Weights::Wide(weights) => {
                weights.iter().map(|&w| Integer::from(i64::from(w))).collect()
            }
            Weights::Integers(weights) => weights.to_vec(),
        }
    }

    /// The dot product with `vector`, exactly: as long as the shorter of
    /// the two, as in every form.
    #[must_use]
    pub fn dot(&self, vector: &[Integer]) -> Integer {
        match &self.weights {
            Weights::Narrow(weights) => {
                weights.iter().zip(vector).map(|(&w, x)| Integer::from(i64::from(w)) * x).sum()
            }
            Weights::Wide(weights) => {
                weights.iter().zip(vector).map(|(&w, x)| Integer::from(i64::from(w)) * x).sum()
            }
            Weights::Integers(weights) => weights.iter().zip(vector).map(|(w, x)| w * x).sum(),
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
            Weights::Narrow(weights) => {
                over_small(form, weights.iter().map(|&w| i32::from(w)), store)
            }
            Weights::Wide(weights) => over_small(form, weights.iter().copied(), store),
            Weights::Integers(weights) => {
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
            Weights::Narrow(weights) => {
                weights.iter().map(|&w| letter(i64::from(w), store)).collect()
            }
            Weights::Wide(weights) => {
                weights.iter().map(|&w| letter(i64::from(w), store)).collect()
            }
            Weights::Integers(_) => return self.encode(store),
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

/// `weight` in the type `T`, if it fits.
fn small<T: TryFrom<i64>>(weight: &Integer) -> Option<T> {
    i64::try_from(weight).ok().and_then(|weight| T::try_from(weight).ok())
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
