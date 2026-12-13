//! The float pass's products of matrices and vectors as terms: the
//! library's `float_matrix_apply` in binary32, a loop of correctly rounded
//! multiplications and additions from +0, which is the order the float
//! pass is defined in.

use lambda_library::{Components, Float32, FloatFormat, Floating, Function3, Library, List, Typed};

use super::error::StagedError;
use super::report::{ProductShape, Work};
use super::runner::Runner;
use super::step::Step;
use crate::float::{FloatProduct, FloatSteps};
use crate::journal::{RowRange, WeightsRef};

/// `float_matrix_apply` read at lists of a length known when the model is
/// read.
type MatrixApply = Function3<FloatFormat<24, 8>, List<List<Float32>>, List<Float32>, List<Float32>>;

/// The steps of a float pass, computed by a [`Runner`]: the products of
/// matrices and vectors as applications of `float_matrix_apply` to
/// binary32, each in a store of its own, every other step natively. A
/// product's result is compared bit for bit, the one NaN equal to itself.
pub struct FloatTermSteps<'a> {
    runner: &'a mut Runner,
    library: &'a Library,
    apply: Typed<MatrixApply>,
}

impl<'a> FloatTermSteps<'a> {
    /// The steps run by `runner` with the components of `library`.
    #[must_use]
    pub fn new(runner: &'a mut Runner, library: &'a Library, components: &Components) -> Self {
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
            |recipe| {
                let matrix = || -> Vec<Vec<Floating<24, 8>>> {
                    (0..shape.rows)
                        .map(|row| {
                            let start = row * shape.columns;
                            let row = &product.rows[start..start + shape.columns];
                            row.iter().copied().map(Floating::from_f32).collect()
                        })
                        .collect()
                };
                let vector: Vec<Floating<24, 8>> =
                    product.input.iter().copied().map(Floating::from_f32).collect();
                let apply = recipe.component("float_matrix_apply", apply)?;
                let format = recipe.value::<FloatFormat<24, 8>>(&())?;
                let matrix = match product.part {
                    Some(part) => {
                        let reference = WeightsRef { part, rows: RowRange::first(shape.rows) };
                        recipe.weights(reference, |building| {
                            building.encode::<List<List<Float32>>>(&matrix())
                        })
                    }
                    None => recipe.value::<List<List<Float32>>>(&matrix())?,
                };
                let vector = recipe.value::<List<Float32>>(&vector)?;
                let partial = recipe.apply(apply, format);
                let partial = recipe.apply(partial, matrix);
                Ok(recipe.apply(partial, vector))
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
