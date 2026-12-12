//! The integer pass's products of matrices and vectors as terms: the
//! library's `integer_matrix_apply`, row by row an accumulator.

use lambda_library::{Components, Function2, Integer, List, ReferenceOverflow, Signed, Typed};
use lambda_term::TermStore;

use super::error::StagedError;
use super::report::ProductShape;
use super::runner::Runner;
use super::step::Step;
use crate::integer::{Product, Steps};

/// The type the integer pass reads `integer_matrix_apply` at: its
/// matrices and vectors are lists of a length known when the model is
/// read, which is what a vector of a fixed length is a term of.
type MatrixApply = Function2<List<List<Signed>>, List<Signed>, List<Signed>>;

/// The steps of an integer pass, computed by a [`Runner`] in a store: the
/// products of matrices and vectors as applications of
/// `integer_matrix_apply`, every other step natively. It borrows the
/// runner and the store for as long as it is used, a position or a run;
/// the runner keeps what they cost.
pub struct IntegerTermSteps<'a> {
    runner: &'a mut Runner,
    store: &'a mut TermStore,
    apply: Typed<MatrixApply>,
}

impl<'a> IntegerTermSteps<'a> {
    /// The steps run by `runner` in `store`, which holds `components`.
    #[must_use]
    pub fn new(runner: &'a mut Runner, store: &'a mut TermStore, components: &Components) -> Self {
        // Every matrix and vector is a list, whatever its length: the term
        // of any one length is the term of all.
        let apply = Typed::assume(components.data.matrix.integer_apply::<1, 1>().term().term());
        Self { runner, store, apply }
    }
}

impl Steps for IntegerTermSteps<'_> {
    type Error = StagedError;

    fn product(&mut self, product: Product<'_>, output: &mut Vec<i128>) -> Result<(), StagedError> {
        let shape = ProductShape { rows: product.row_count(), columns: product.columns };
        let apply = self.apply;
        let staged = self.runner.run(
            self.store,
            product.step,
            Some(shape),
            |store| {
                let matrix: Vec<Vec<Integer>> = (0..shape.rows)
                    .map(|row| {
                        (0..shape.columns)
                            .map(|column| {
                                Integer::from(product.rows.get(row * shape.columns + column))
                            })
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
