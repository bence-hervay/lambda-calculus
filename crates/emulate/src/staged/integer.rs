//! The integer pass's products of matrices and vectors as terms: the
//! library's `integer_matrix_apply`, row by row an accumulator.

use lambda_library::{
    Binary, Church, Components, Function, Function2, Integer, Library, List, Natural,
    ReferenceOverflow, Signed, Typed,
};

use super::error::StagedError;
use super::recipe::{Part, Recipe};
use super::report::{ProductShape, Work};
use super::runner::Runner;
use super::step::Step;
use crate::integer::{Product, Rows, Steps, reciprocal, square_root};
use crate::journal::{RowRange, WeightsRef};

/// A product of a matrix and a vector read at lists, whose lengths are
/// known when the model is read: a vector of a fixed length is a term of
/// a list.
type MatrixApply = Function2<List<List<Signed>>, List<Signed>, List<Signed>>;

/// A function from a row of a matrix to its entry of the product.
type RowFunction = Function<List<Signed>, Signed>;

/// `map` read at the rows of a matrix.
type MapRows = Function2<RowFunction, List<List<Signed>>, List<Signed>>;

/// The library's components that the integer pass's steps apply.
#[derive(Clone, Copy)]
struct Terms {
    /// `integer_matrix_apply`, which is `accumulator_rows`: it compiles
    /// the rows of a matrix of weights once.
    rows: Typed<MatrixApply>,
    /// `accumulator_dot`, which prepares its first vector once.
    dot: Typed<Function2<List<Signed>, List<Signed>, Signed>>,
    /// `map`, read at the rows of a matrix.
    map: Typed<MapRows>,
    /// `binary_square_root`.
    square_root: Typed<Function<Binary, Binary>>,
    /// `binary_quotient`, rounded down.
    quotient: Typed<Function2<Binary, Binary, Binary>>,
    /// `binary_add`.
    add: Typed<Function2<Binary, Binary, Binary>>,
    /// `binary_shift_right`.
    shift_right: Typed<Function2<Binary, Church, Binary>>,
}

/// The steps of an integer pass, computed by a [`Runner`], each in a store
/// of its own:
///
/// * a product of weights and a vector is `integer_matrix_apply`, which
///   compiles the weights;
/// * a product of cached activations and a vector (the keys and a query,
///   the values and the powers) is `map (accumulator_dot v)` over the
///   rows, which prepares the vector once for every row;
/// * a square root is `binary_square_root`;
/// * the reciprocal `round(2^k / d)` is
///   `binary_quotient (binary_add 2^k (binary_shift_right d 1)) d`;
///
/// and every other step natively. It borrows the runner and the library
/// for as long as it is used, a position or a run; the runner keeps what
/// they cost, and its journal what they did.
pub struct IntegerTermSteps<'a> {
    runner: &'a mut Runner,
    library: &'a Library,
    terms: Terms,
}

impl<'a> IntegerTermSteps<'a> {
    /// The steps run by `runner` with the components of `library`.
    #[must_use]
    pub fn new(runner: &'a mut Runner, library: &'a Library, components: &Components) -> Self {
        let natural = &components.natural;
        // Every matrix and vector is a list, whatever its length: the term
        // of any one length is the term of all.
        let terms = Terms {
            rows: Typed::assume(components.data.matrix.integer_apply::<1, 1>().term().term()),
            dot: components.integer.accumulator.dot().term(),
            map: components.data.list.map::<List<Signed>, Signed>().term(),
            square_root: natural.binary_arithmetic.square_root().term(),
            quotient: natural.binary_arithmetic.quotient().term(),
            add: natural.binary.add().term(),
            shift_right: natural.binary_bits.shift_right().term(),
        };
        Self { runner, library, terms }
    }

    /// A natural number that a term made, as the `u128` the pass holds.
    fn small(step: Step, number: &Natural) -> Result<u128, StagedError> {
        u128::try_from(number).map_err(|_| StagedError::TooLarge { step })
    }
}

/// A natural number of the native pass as the library's.
fn natural(value: u128) -> Natural {
    Natural::from_u128(value)
}

/// The rows of `product` as the library's integers.
fn matrix(product: &Product<'_>, shape: ProductShape) -> Vec<Vec<Integer>> {
    (0..shape.rows)
        .map(|row| {
            (0..shape.columns)
                .map(|column| Integer::from(product.rows.get(row * shape.columns + column)))
                .collect()
        })
        .collect()
}

/// The application of `product`: `integer_matrix_apply` to the weights
/// by reference and the vector, or `map (accumulator_dot v)` over the
/// rows of activations.
fn product_application(
    recipe: &mut Recipe<'_>,
    terms: Terms,
    product: &Product<'_>,
    shape: ProductShape,
) -> Result<Part<List<Signed>>, StagedError> {
    let vector: Vec<Integer> = product.input.iter().map(|&entry| Integer::from(entry)).collect();
    if let Rows::Weights { part, .. } = product.rows {
        let rows = recipe.component("integer_matrix_apply", terms.rows)?;
        let reference = WeightsRef { part, rows: RowRange::first(shape.rows) };
        let weights = recipe.weights(reference, |building| {
            building.encode::<List<List<Signed>>>(&matrix(product, shape))
        });
        let vector = recipe.value::<List<Signed>>(&vector)?;
        let partial = recipe.apply(rows, weights);
        Ok(recipe.apply(partial, vector))
    } else {
        let dot = recipe.component("accumulator_dot", terms.dot)?;
        let map = recipe.component("map", terms.map)?;
        let vector = recipe.value::<List<Signed>>(&vector)?;
        let matrix = recipe.value::<List<List<Signed>>>(&matrix(product, shape))?;
        let prepared = recipe.apply(dot, vector);
        let partial = recipe.apply(map, prepared);
        Ok(recipe.apply(partial, matrix))
    }
}

impl Steps for IntegerTermSteps<'_> {
    type Error = StagedError;

    fn product(&mut self, product: Product<'_>, output: &mut Vec<i128>) -> Result<(), StagedError> {
        let shape = ProductShape { rows: product.row_count(), columns: product.columns };
        let terms = self.terms;
        let products = self.runner.run(
            self.library,
            product.step,
            Work::Product(shape),
            |recipe| product_application(recipe, terms, &product, shape),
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

    fn square_root(&mut self, value: u128) -> Result<u128, StagedError> {
        let terms = self.terms;
        let root = self.runner.run(
            self.library,
            Step::SquareRoot,
            Work::Operations(1),
            |recipe| {
                let square_root = recipe.component("binary_square_root", terms.square_root)?;
                let value = recipe.value::<Binary>(&natural(value))?;
                Ok(recipe.apply(square_root, value))
            },
            || Ok(natural(square_root(value))),
        )?;
        Self::small(Step::SquareRoot, &root)
    }

    fn reciprocal(&mut self, divisor: u128, bits: u32) -> Result<u128, StagedError> {
        let terms = self.terms;
        let power = Natural::from(2_u64).power(bits);
        let inverse = self.runner.run(
            self.library,
            Step::Reciprocal,
            Work::Operations(1),
            |recipe| {
                let quotient = recipe.component("binary_quotient", terms.quotient)?;
                let add = recipe.component("binary_add", terms.add)?;
                let shift_right = recipe.component("binary_shift_right", terms.shift_right)?;
                let divisor = recipe.value::<Binary>(&natural(divisor))?;
                let power = recipe.value::<Binary>(&power)?;
                let one = recipe.value::<Church>(&1)?;
                let shifted = recipe.apply(shift_right, divisor);
                let half = recipe.apply(shifted, one);
                let adding = recipe.apply(add, power);
                let numerator = recipe.apply(adding, half);
                let dividing = recipe.apply(quotient, numerator);
                Ok(recipe.apply(dividing, divisor))
            },
            || Ok(natural(reciprocal(divisor, bits))),
        )?;
        Self::small(Step::Reciprocal, &inverse)
    }

    fn native<R>(&mut self, step: Step, operations: u64, compute: impl FnOnce() -> R) -> R {
        self.runner.native(step, operations, compute)
    }
}
