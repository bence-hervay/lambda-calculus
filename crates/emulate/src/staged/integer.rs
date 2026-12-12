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

/// The steps of an integer pass, computed by a [`Runner`]: the products
/// of matrices and vectors as applications of `integer_matrix_apply`, each
/// in a store of its own, every other step natively. It borrows the runner
/// and the library's store for as long as it is used, a position or a
/// run; the runner keeps what they cost.
pub struct IntegerTermSteps<'a> {
    runner: &'a mut Runner,
    library: &'a TermStore,
    apply: Typed<MatrixApply>,
}

impl<'a> IntegerTermSteps<'a> {
    /// The steps run by `runner` with the components of `library`.
    #[must_use]
    pub fn new(runner: &'a mut Runner, library: &'a TermStore, components: &Components) -> Self {
        // Every matrix and vector is a list, whatever its length: the term
        // of any one length is the term of all.
        let apply = Typed::assume(components.data.matrix.integer_apply::<1, 1>().term().term());
        Self { runner, library, apply }
    }
}

impl Steps for IntegerTermSteps<'_> {
    type Error = StagedError;

    fn product(&mut self, product: Product<'_>, output: &mut Vec<i128>) -> Result<(), StagedError> {
        let shape = ProductShape { rows: product.row_count(), columns: product.columns };
        let apply = self.apply;
        let products = self.runner.run(
            self.library,
            product.step,
            Some(shape),
            |building| {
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
                let apply = building.import(apply);
                let matrix = building.encode::<List<List<Signed>>>(&matrix);
                let vector = building.encode::<List<Signed>>(&vector);
                let partial = apply.apply(matrix, building.store());
                partial.apply(vector, building.store())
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
        for entry in &products {
            let entry =
                i64::try_from(entry).map_err(|_| StagedError::TooLarge { step: product.step })?;
            output.push(i128::from(entry));
        }
        Ok(())
    }

    fn native<R>(&mut self, step: Step, operations: u64, compute: impl FnOnce() -> R) -> R {
        self.runner.native(step, operations, compute)
    }
}
