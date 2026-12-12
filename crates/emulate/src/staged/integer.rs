//! The integer pass's products of matrices and vectors as terms: the
//! library's `integer_matrix_apply`, row by row an accumulator.

use std::collections::BTreeMap;

use lambda_library::{Components, Function2, Integer, List, ReferenceOverflow, Signed, Typed};
use lambda_term::TermStore;

use super::error::StagedError;
use super::runner::Runner;
use super::step::Step;
use crate::integer::{Product, Steps};

/// The type the integer pass reads `integer_matrix_apply` at: its
/// matrices and vectors are lists of a length known when the model is
/// read, which is what a vector of a fixed length is a term of.
type MatrixApply = Function2<List<List<Signed>>, List<Signed>, List<Signed>>;

/// The cost of the products of one shape that were reduced.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ShapeCost {
    /// How many products of this shape were reduced.
    pub reduced: u64,
    /// Their beta-steps.
    pub beta_steps: u64,
}

/// The steps of an integer pass, computed by a [`Runner`] in a store: the
/// products of matrices and vectors as applications of
/// `integer_matrix_apply`, every other step natively.
pub struct TermSteps<'a> {
    runner: &'a mut Runner,
    store: &'a mut TermStore,
    apply: Typed<MatrixApply>,
    shapes: BTreeMap<(Step, usize, usize), ShapeCost>,
}

impl<'a> TermSteps<'a> {
    /// The steps run by `runner` in `store`, which holds `components`.
    #[must_use]
    pub fn new(runner: &'a mut Runner, store: &'a mut TermStore, components: &Components) -> Self {
        // Every matrix and vector is a list, whatever its length: the term
        // of any one length is the term of all.
        let apply = Typed::assume(components.data.matrix.integer_apply::<1, 1>().term().term());
        Self { runner, store, apply, shapes: BTreeMap::new() }
    }

    /// The beta-steps of the reduced products by kind and shape (rows,
    /// columns).
    #[must_use]
    pub const fn shapes(&self) -> &BTreeMap<(Step, usize, usize), ShapeCost> {
        &self.shapes
    }
}

impl Steps for TermSteps<'_> {
    type Error = StagedError;

    fn product(&mut self, product: Product<'_>, output: &mut Vec<i128>) -> Result<(), StagedError> {
        let (rows, columns) = (product.row_count(), product.columns);
        let apply = self.apply;
        let before = self.runner.report().get(product.step).beta_steps;
        let reduced_before = self.runner.report().get(product.step).reduced;
        let staged = self.runner.run(
            self.store,
            product.step,
            (rows * columns) as u64,
            |store| {
                let matrix: Vec<Vec<Integer>> = (0..rows)
                    .map(|row| {
                        (0..columns)
                            .map(|column| Integer::from(product.rows.get(row * columns + column)))
                            .collect()
                    })
                    .collect();
                let vector: Vec<Integer> =
                    product.input.iter().map(|&entry| Integer::from(entry)).collect();
                let matrix = Typed::<List<List<Signed>>>::encode(&matrix, store);
                let vector = Typed::<List<Signed>>::encode(&vector, store);
                apply.apply(matrix, store).apply(vector, store)
            },
            || {
                product
                    .native()
                    .into_iter()
                    .map(|entry| {
                        i64::try_from(entry)
                            .map(Integer::from)
                            .map_err(|_| ReferenceOverflow { native_type: "i64" })
                    })
                    .collect()
            },
        )?;
        let report = self.runner.report().get(product.step);
        if report.reduced > reduced_before {
            let cost = self.shapes.entry((product.step, rows, columns)).or_default();
            cost.reduced += 1;
            cost.beta_steps += report.beta_steps - before;
        }
        output.clear();
        for entry in staged.value() {
            let entry =
                i64::try_from(entry).map_err(|_| StagedError::TooLarge { step: product.step })?;
            output.push(i128::from(entry));
        }
        Ok(())
    }

    fn native<R>(&mut self, step: Step, compute: impl FnOnce() -> R) -> R {
        self.runner.native(step, compute)
    }
}
