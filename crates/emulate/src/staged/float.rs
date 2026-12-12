//! The float pass's products of matrices and vectors as terms: the
//! library's `float_matrix_apply` in binary32, a loop of correctly rounded
//! multiplications and additions from +0, which is the order the float
//! pass is defined in.

use lambda_library::{Components, Float32, FloatFormat, Floating, Function2, List, Typed};
use lambda_term::TermStore;

use super::error::StagedError;
use super::report::ProductShape;
use super::runner::Runner;
use super::step::Step;
use crate::float::{FloatProduct, FloatSteps};

/// `float_matrix_apply` with its format given, read at lists of a length
/// known when the model is read.
type MatrixApply = Function2<List<List<Float32>>, List<Float32>, List<Float32>>;

/// The steps of a float pass, computed by a [`Runner`] in a store: the
/// products of matrices and vectors as applications of
/// `float_matrix_apply` to binary32, every other step natively. A
/// product's result is compared bit for bit, the one NaN equal to itself.
pub struct FloatTermSteps<'a> {
    runner: &'a mut Runner,
    store: &'a mut TermStore,
    apply: Typed<MatrixApply>,
}

impl<'a> FloatTermSteps<'a> {
    /// The steps run by `runner` in `store`, which holds `components`.
    #[must_use]
    pub fn new(runner: &'a mut Runner, store: &'a mut TermStore, components: &Components) -> Self {
        let format = Typed::<FloatFormat<24, 8>>::encode(&(), store);
        // Every matrix and vector is a list, whatever its length: the term
        // of any one length is the term of all.
        let apply =
            components.float.linear.matrix_apply::<24, 8, 1, 1>().term().apply(format, store);
        Self { runner, store, apply: Typed::assume(apply.term()) }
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
        let staged = self.runner.run(
            self.store,
            product.step,
            Some(shape),
            |store| {
                let matrix: Vec<Vec<Floating<24, 8>>> = (0..shape.rows)
                    .map(|row| {
                        let start = row * shape.columns;
                        let row = &product.rows[start..start + shape.columns];
                        row.iter().copied().map(Floating::from_f32).collect()
                    })
                    .collect();
                let vector: Vec<Floating<24, 8>> =
                    product.input.iter().copied().map(Floating::from_f32).collect();
                let matrix = Typed::<List<List<Float32>>>::encode(&matrix, store);
                let vector = Typed::<List<Float32>>::encode(&vector, store);
                apply.apply(matrix, store).apply(vector, store)
            },
            || {
                let mut native = vec![0.0; shape.rows];
                product.native(&mut native);
                Ok(native.into_iter().map(Floating::from_f32).collect())
            },
        )?;
        for (entry, value) in output.iter_mut().zip(staged.value()) {
            *entry = value.to_f32();
        }
        Ok(())
    }

    fn native<R>(&mut self, step: Step, compute: impl FnOnce() -> R) -> R {
        self.runner.native(step, compute)
    }
}
