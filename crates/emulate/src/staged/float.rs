//! The float pass's products of matrices and vectors as terms: the
//! library's `float_matrix_apply` in binary32, a loop of correctly rounded
//! multiplications and additions from +0, which is the order the float
//! pass is defined in.

use lambda_library::{Components, Float32, FloatFormat, Floating, Function3, List, Typed};
use lambda_term::TermStore;

use super::error::StagedError;
use super::report::{ProductShape, Work};
use super::runner::Runner;
use super::step::Step;
use crate::float::{FloatProduct, FloatSteps};

/// `float_matrix_apply` read at lists of a length known when the model is
/// read.
type MatrixApply = Function3<FloatFormat<24, 8>, List<List<Float32>>, List<Float32>, List<Float32>>;

/// The steps of a float pass, computed by a [`Runner`]: the products of
/// matrices and vectors as applications of `float_matrix_apply` to
/// binary32, each in a store of its own, every other step natively. A
/// product's result is compared bit for bit, the one NaN equal to itself.
pub struct FloatTermSteps<'a> {
    runner: &'a mut Runner,
    library: &'a TermStore,
    apply: Typed<MatrixApply>,
}

impl<'a> FloatTermSteps<'a> {
    /// The steps run by `runner` with the components of `library`.
    #[must_use]
    pub fn new(runner: &'a mut Runner, library: &'a TermStore, components: &Components) -> Self {
        // Every matrix and vector is a list, whatever its length: the term
        // of any one length is the term of all.
        let apply = components.float.linear.matrix_apply::<24, 8, 1, 1>().term().term();
        Self { runner, library, apply: Typed::assume(apply) }
    }
}

impl FloatSteps for FloatTermSteps<'_> {
    type Error = StagedError;

    fn product(
        &mut self,
        product: FloatProduct<'_>,
        output: &mut [f32],
    ) -> Result<(), StagedError> {
        let shape = ProductShape { rows: product.row_count(), columns: product.columns };
        let apply = self.apply;
        let products = self.runner.run(
            self.library,
            product.step,
            Work::Product(shape),
            |building| {
                let matrix: Vec<Vec<Floating<24, 8>>> = (0..shape.rows)
                    .map(|row| {
                        let start = row * shape.columns;
                        let row = &product.rows[start..start + shape.columns];
                        row.iter().copied().map(Floating::from_f32).collect()
                    })
                    .collect();
                let vector: Vec<Floating<24, 8>> =
                    product.input.iter().copied().map(Floating::from_f32).collect();
                let apply = building.import(apply);
                let format = building.encode::<FloatFormat<24, 8>>(&());
                let matrix = building.encode::<List<List<Float32>>>(&matrix);
                let vector = building.encode::<List<Float32>>(&vector);
                let partial = apply.apply(format, building.store());
                let partial = partial.apply(matrix, building.store());
                partial.apply(vector, building.store())
            },
            || {
                let mut native = vec![0.0; shape.rows];
                product.native(&mut native);
                Ok(native.into_iter().map(Floating::from_f32).collect())
            },
        )?;
        for (entry, value) in output.iter_mut().zip(&products) {
            *entry = value.to_f32();
        }
        Ok(())
    }

    fn native<R>(&mut self, step: Step, operations: u64, compute: impl FnOnce() -> R) -> R {
        self.runner.native(step, operations, compute)
    }
}
