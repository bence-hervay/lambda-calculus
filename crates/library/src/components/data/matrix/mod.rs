//! Matrices: vectors of rows of one length.
//!
//! A [`Matrix<A, M, N>`] of `M` rows and `N` columns is a
//! [`Vector`] of `M` rows, each a vector of `N`
//! entries, and so a list of lists. The types say which shapes fit: the
//! product of an `M × K` and a `K × N` matrix is `M × N`.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let store = library.store_mut();
//! let product = components
//!     .data
//!     .matrix
//!     .church_multiply::<2, 3, 1>()
//!     .apply_to([[1, 2, 3], [4, 5, 6]], store)
//!     .apply_to([[1], [0], [2]], store);
//! assert_eq!(product.reference(), Ok(&[[7], [16]]));
//! assert_eq!(library.evaluate(product.term(), Fuel::steps(100_000)), Ok([[7], [16]]));
//! ```
//!
//! and operands that do not fit do not compile:
//!
//! ```compile_fail,E0308
//! # use lambda_library::StandardLibrary;
//! # use lambda_library::reference::Specified;
//! # use lambda_library::typed::{Church, Matrix};
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let store = library.store_mut();
//! let rows = Specified::<Matrix<Church, 2, 3>>::value([[1, 2, 3], [4, 5, 6]], store);
//! // A 2 × 3 matrix times a 2 × 3 matrix: the second needs three rows.
//! let product = components.data.matrix.church_multiply().apply(&rows, store).apply(&rows, store);
//! ```
//!
//! A matrix with no rows is the empty list whatever its width, so the term
//! does not record the width: transposing it gives no rows rather than `N`
//! empty ones, and the product with a right operand of no rows gives rows
//! without entries. Read back at a type that promises `N > 0` of them,
//! such a result is a [length error](crate::encoding::Found::Length).
//!
//! The operations on entries are arguments (the `_with` forms) as for
//! [vectors](super::vector), and the `church_`, `binary_` and `integer_`
//! forms apply them to the operations of a number system.
//!
//! The integer form is the [accumulator](crate::components::integer::accumulator)'s
//! product: `integer_matrix_apply m` compiles every row of `m` once, each
//! entry into the function of its digits in base four, and prepares every
//! vector once for all the rows, which add it up in two's complement; a
//! matrix of fewer than eight rows multiplies integers instead. Kept and
//! applied to many vectors, as a layer of a model applies its weights to
//! every position, a layer of eight positions of width eight with entries
//! of four or seven bits takes about half the steps of the plain form, and
//! applied to a single vector about two thirds of them. The binary form
//! compiles every row of the left matrix into its dot product, a function
//! of the vector that holds the multiplication by every entry of the row,
//! whose multiplications read the first number before they ask for the
//! second, so that kept it reads every entry once and not once a vector.
//! The `_with` forms and the Church ones do not compile their rows, since
//! a multiplication that does nothing until it has both numbers would gain
//! nothing for those steps.
//!
//! A model's matrix carries the form of its product as data, chosen when
//! its weights are encoded: a [`crate::FormedMatrix`], whose term as a
//! value, [`TaggedRows`], is the pair of its form as a
//! [`FormTag`] and its rows in the form's own encoding.
//! `integer_matrix_apply_formed m v` is its product with `v` in every
//! form, one definition generated from the forms: it chooses the form's
//! preparation and row by the tag once a product and maps the rows, each
//! made by the row, over one preparation of `v`, by `accumulator_apply`.
//! It takes a fixed handful of beta-steps a product beyond the form's own
//! whole product, whatever the rows.
//!
//! What a compiled row costs in memory decides against keeping it for a
//! large matrix: kept for a second vector, the compiled rows hold close to
//! thirty objects of the heap an entry, many times what the entry takes in
//! the term, and a matrix of many millions of entries cannot keep them. `integer_matrix_apply_plain`
//! is the plain form of the integers: it reads every row again for every
//! vector, uses it and lets it go, so that what is alive at once grows
//! with the rows and the columns and not with the entries. The laws state
//! both: the peak of the plain product, and a sharing pair of how much
//! more the compiled one holds when it is kept for a second vector.
//!
//! What lost: turning the entries into a matrix of multipliers and taking
//! the dot product of a row of them with the vector costs about twelve
//! steps an entry more than the plain form when applied once. Before the
//! accumulator, a pass of the reversing demonstration took 34 492
//! beta-steps with it and 26 224 with compiled rows, and one of the dense
//! model of width eight 878 628 and 853 122.
//!
//! The `fixed_` forms take the scale `s` first and are the integer forms
//! with every entry rescaled once, by a map over the result: each entry is
//! the exact dot product of its row and column rounded, which by design is
//! not the sum of rounded products. At the scale `k`, on the entries of
//! the laws, that is `10k + 95` beta-steps more than the integer form for
//! a `2 × 2` matrix times a vector and `20k + 205` for the product of two:
//! the rescales, and from 6 to 16 steps an entry for the map.
//!
//! The plumbing, what a component costs besides the operations on entries
//! ([laws](crate::cost::law) in `laws.rs`), is for `n × n` matrices, from
//! `n = 2` on: a transposition `14n² + 12n + 7` beta-steps, a matrix times
//! a vector `10n² + 17n + 19` with `n²` multiplications and additions, and
//! a product `10n³ + 25n² + 28n + 26` with `n³` of each. The time goes to
//! the entries: with binary numerals of eight bits a multiplication alone
//! costs some five hundred steps.
//!
//! What lost: the research's product, `13n³ + 31n² + 30n + 36` steps of
//! plumbing as it said, hands the operations on at every step of every dot
//! product and transposes by folding a zip over an endless list of empty
//! columns, which costs `15n²` against `14n²`. Written under the binder of
//! the row, the transposition is done again for every row:
//! `24n³ + 17n² + 23n + 24`. A product that sums scaled rows instead of
//! transposing saves the `n²` additions of zero but costs
//! `20n³ + 5n² + 22n + 16`.

mod formed;
mod laws;
#[cfg(test)]
mod tests;

pub use self::formed::{
    AppliedRow, FormTag, FormedVector, RowApply, TaggedRow, TaggedRows, apply_by_rows,
};
use super::vector::{Operation, dot_operations, try_map};
use crate::component_group;
use crate::components::Naming;
use crate::components::integer::accumulator::{FormedMatrix, ProductForm, WeightRow};
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, curried, ternary, unary};
use crate::reference::{IntoReference, ReferenceOverflow, Specified, Supply, projections};
use crate::typed::number::Binary;
use crate::typed::{
    Church, Fixed, Function, Function2, Function3, Function5, List, Matrix, NativeFunction,
    Optional, Signed, TermType, Typed, Vector,
};

component_group! {
    /// Matrices as lists of rows: map, zip, transposition, row lookup and
    /// the products with a vector and with a matrix.
    pub struct Matrices {
        family: "data",
        group: "matrix",
        names: Naming::Prefixed(&[
            "matrix",
            "church_matrix",
            "binary_matrix",
            "integer_matrix",
            "fixed_matrix",
        ]),
        definitions: formed::definitions(),
        laws: laws::laws,
    }

    /// A function applied to every entry.
    map<A, B>[M = 2, N = 3] = "matrix_map":
        Function2<Function<A, B>, Matrix<A, M, N>, Matrix<B, M, N>>
        => binary(|function: NativeFunction<A, B>, matrix: [[A::Value; N]; M]| {
            try_map(matrix, |row| try_map(row, |entry| function(entry)))
        });

    /// A function applied to the entries of two matrices at the same
    /// place.
    zip_with<A, B, C>[M = 2, N = 3] = "matrix_zip_with":
        Function3<Function2<A, B, C>, Matrix<A, M, N>, Matrix<B, M, N>, Matrix<C, M, N>>
        => ternary(
            |function: NativeFunction<A, Function<B, C>>,
             left: [[A::Value; N]; M],
             right: [[B::Value; N]; M]| {
                let mut right = right.into_iter().flatten();
                try_map(left, |row| {
                    try_map(row, |x| match right.next() {
                        Some(y) => function(x)?(y),
                        None => unreachable!("two matrices of one type have the same shape"),
                    })
                })
            },
        ), checked with |library: &mut Library| {
            Ok(projections::<Church>(library.store_mut()).map(|projection| (projection,)).into())
        };

    /// The row at a position counted from zero, given as a Church numeral,
    /// or nothing past the last row.
    row<A>[M = 3, N = 2] = "matrix_row":
        Function2<Matrix<A, M, N>, Church, Optional<Vector<A, N>>>
        => binary(|matrix: [[A::Value; N]; M], position: u64| {
            usize::try_from(position).ok().and_then(|position| matrix.into_iter().nth(position))
        });

    /// The columns as rows. A matrix without rows gives none, which at a
    /// type with `N > 0` rows does not read back (see the module).
    transpose<A>[M = 2, N = 3] = "matrix_transpose": Function<Matrix<A, M, N>, Matrix<A, N, M>>
        => unary(|matrix: [[A::Value; N]; M]| transposed(&matrix));

    /// The matrix times a column vector: the dot product of every row with
    /// it, made with the operations given.
    apply_with<A>[M = 2, N = 3] = "matrix_apply_with":
        Function5<Operation<A>, Operation<A>, A, Matrix<A, M, N>, Vector<A, N>, Vector<A, M>>
        => curried(
            |add: NativeFunction<A, Function<A, A>>,
             multiply: NativeFunction<A, Function<A, A>>,
             zero: A::Value,
             matrix: [[A::Value; N]; M],
             vector: [A::Value; N]| {
                try_map(matrix, |row| dot::<A, N>(&add, &multiply, &zero, row, vector.clone()))
            },
        ), checked with dot_operations;

    /// The product of an `M × K` and a `K × N` matrix, made with the
    /// operations given: entry `(i, j)` is the dot product of row `i` of
    /// the first and column `j` of the second.
    multiply_with<A>[M = 2, K = 3, N = 2] = "matrix_multiply_with":
        Function5<Operation<A>, Operation<A>, A, Matrix<A, M, K>, Matrix<A, K, N>, Matrix<A, M, N>>
        => curried(
            |add: NativeFunction<A, Function<A, A>>,
             multiply: NativeFunction<A, Function<A, A>>,
             zero: A::Value,
             left: [[A::Value; K]; M],
             right: [[A::Value; N]; K]| {
                let columns = transposed(&right);
                try_map(left, |row| {
                    try_map(columns.clone(), |column| {
                        dot::<A, K>(&add, &multiply, &zero, row.clone(), column)
                    })
                })
            },
        ), checked with dot_operations;

    /// A matrix of Church numerals times a vector of them.
    church_apply[M = 2, N = 3] = "church_matrix_apply":
        Function2<Matrix<Church, M, N>, Vector<Church, N>, Vector<Church, M>>
        => binary(|matrix: [[u64; N]; M], vector: [u64; N]| {
            try_map(matrix, |row| church_dot(&row, &vector))
        });

    /// A matrix of binary numerals times a vector of them.
    binary_apply[M = 2, N = 3] = "binary_matrix_apply":
        Function2<Matrix<Binary, M, N>, Vector<Binary, N>, Vector<Binary, M>>
        => binary(|matrix: [[Natural; N]; M], vector: [Natural; N]| {
            matrix.map(|row| binary_dot(&row, &vector))
        });

    /// The product of two matrices of Church numerals.
    church_multiply[M = 2, K = 3, N = 2] = "church_matrix_multiply":
        Function2<Matrix<Church, M, K>, Matrix<Church, K, N>, Matrix<Church, M, N>>
        => binary(|left: [[u64; K]; M], right: [[u64; N]; K]| {
            let columns = transposed(&right);
            try_map(left, |row| try_map(columns, |column| church_dot(&row, &column)))
        });

    /// The product of two matrices of binary numerals.
    binary_multiply[M = 2, K = 3, N = 2] = "binary_matrix_multiply":
        Function2<Matrix<Binary, M, K>, Matrix<Binary, K, N>, Matrix<Binary, M, N>>
        => binary(|left: [[Natural; K]; M], right: [[Natural; N]; K]| {
            let columns = transposed(&right);
            left.map(|row| columns.clone().map(|column| binary_dot(&row, &column)))
        });

    /// A matrix of signed integers times a vector of them.
    integer_apply[M = 2, N = 3] = "integer_matrix_apply":
        Function2<Matrix<Signed, M, N>, Vector<Signed, N>, Vector<Signed, M>>
        => binary(|matrix: [[Integer; N]; M], vector: [Integer; N]| {
            matrix.map(|row| integer_dot(&row, &vector))
        });

    /// The product of two matrices of signed integers.
    integer_multiply[M = 2, K = 3, N = 2] = "integer_matrix_multiply":
        Function2<Matrix<Signed, M, K>, Matrix<Signed, K, N>, Matrix<Signed, M, N>>
        => binary(|left: [[Integer; K]; M], right: [[Integer; N]; K]| {
            let columns = transposed(&right);
            left.map(|row| columns.clone().map(|column| integer_dot(&row, &column)))
        });

    /// `fixed_matrix_apply s m v`: the matrix of scale `s` times a column
    /// vector, every entry a dot product added up exactly and rounded once.
    fixed_apply[S = 4, M = 2, N = 3] = "fixed_matrix_apply":
        Function3<Church, Matrix<Fixed<S>, M, N>, Vector<Fixed<S>, N>, Vector<Fixed<S>, M>>
        => ternary(|scale: u64, matrix: [[Integer; N]; M], vector: [Integer; N]| {
            matrix.map(|row| integer_dot(&row, &vector).shift_right_rounded(scale))
        });

    /// `fixed_matrix_multiply s a b`: the product of two matrices of scale
    /// `s`, every entry rounded once.
    fixed_multiply[S = 4, M = 2, K = 3, N = 2] = "fixed_matrix_multiply":
        Function3<Church, Matrix<Fixed<S>, M, K>, Matrix<Fixed<S>, K, N>, Matrix<Fixed<S>, M, N>>
        => ternary(|scale: u64, left: [[Integer; K]; M], right: [[Integer; N]; K]| {
            let columns = transposed(&right);
            left.map(|row| {
                columns.clone().map(|column| integer_dot(&row, &column).shift_right_rounded(scale))
            })
        });

    /// A matrix of signed integers times a vector of them in the plain
    /// form, which reads every row again for every vector and keeps
    /// nothing: for a matrix too large to keep compiled (see the module).
    integer_apply_plain[M = 2, N = 3] = "integer_matrix_apply_plain":
        Function2<Matrix<Signed, M, N>, Vector<Signed, N>, Vector<Signed, M>>
        => binary(|matrix: [[Integer; N]; M], vector: [Integer; N]| {
            matrix.map(|row| integer_dot(&row, &vector))
        });

    /// `integer_matrix_apply_formed m v`: the product of a matrix held in
    /// a form, as [data](TaggedRows), with `v`: the form chosen by its tag,
    /// and the rows made by the form's row mapped over one preparation of
    /// `v` by `accumulator_apply`.
    integer_apply_formed = "integer_matrix_apply_formed":
        Function2<TaggedRows, List<Signed>, List<Signed>>
        => binary(|matrix: FormedMatrix, vector: Vec<Integer>| matrix.product(&vector)),
        checked with formed_matrices_and_vectors;

    /// A row held in a form as data made by its form's row, by the tag:
    /// run on a vector prepared by the form's preparation, the row's dot
    /// product with the vector.
    integer_row_formed = "integer_matrix_row_formed": Function2<TaggedRow, FormedVector, Signed>
        => binary(|row: WeightRow, vector: Vec<Integer>| row.dot(&vector)),
        checked with formed_rows_and_vectors;

    /// A function applied to an argument: a row made applied to a vector
    /// prepared for it, by which a native definition passes a matrix a row
    /// at a time.
    integer_row_apply<A, B> = "integer_matrix_row_apply": Function2<Function<A, B>, A, B>
        => binary(|function: NativeFunction<A, B>, argument: A::Value| function(argument));
}

/// Matrices in every form with vectors as long as their rows: no row, a
/// single weight, rows of zeros and of one weight, rows of weights past
/// sixteen bits in the forms that hold them, rows of the widest weights of
/// the lookup form, rows of ternary weights a block of four and more long,
/// with blocks all zero and all of one sign, and more rows than the plain
/// form is chosen for.
fn formed_cases() -> Vec<(FormedMatrix, Vec<Vec<Integer>>)> {
    let tall: Vec<Vec<i64>> =
        (0..9).map(|row| vec![row * 457 - 2_047, 0, 2_047 - row * 300]).collect();
    let tall: Vec<&[i64]> = tall.iter().map(Vec::as_slice).collect();
    let cases: [(Entries<'_>, Entries<'_>); 8] = [
        (&[], &[&[2, 1]]),
        (&[&[3]], &[&[-7], &[0]]),
        (&[&[1, 2, -3], &[0, 0, 0], &[0, -4, 0]], &[&[5, -6, 7], &[1, 1, 1]]),
        (&[&[40_000, -70_000], &[-1, 1]], &[&[3, -2]]),
        (&[&[4_095, -4_095, 2_080], &[-4_064, 64, -2_081]], &[&[1_023, -1_024, 5]]),
        (&[&[1, 0, -1, 1, -1], &[0, 0, 0, 0, 0], &[-1, -1, 1, 0, 1]], &[&[5, -6, 7, 0, 3]]),
        (&[&[1, 1, 1, 1, 1, 1, 1], &[-1, -1, -1, -1, 0, 0, 0]], &[&[9, -8, 7, 1_023, 0, -1, 2]]),
        (&tall, &[&[13, -11, 1_023], &[-1_024, 0, 7]]),
    ];
    let mut formed = Vec::new();
    for form in ProductForm::ALL {
        for (rows, vectors) in cases {
            let rows = rows.iter().map(|row| integers(row)).collect();
            // A form holds weights up to its maximum only.
            let Ok(matrix) = FormedMatrix::new(form, rows) else { continue };
            formed.push((matrix, vectors.iter().map(|vector| integers(vector)).collect()));
        }
    }
    formed
}

/// The matrices of [`formed_cases`], each with its vectors.
fn formed_matrices_and_vectors(
    library: &mut Library,
) -> Supply<(Specified<TaggedRows>, Specified<List<Signed>>)> {
    let store = library.store_mut();
    let mut supplied = Vec::new();
    for (matrix, vectors) in formed_cases() {
        let matrix = Specified::value(matrix, store);
        for vector in vectors {
            supplied.push((matrix.clone(), Specified::value(vector, store)));
        }
    }
    Ok(supplied)
}

/// The rows of the matrices of [`formed_cases`], each with the matrix's
/// vectors prepared by the form's preparation.
fn formed_rows_and_vectors(
    library: &mut Library,
) -> Supply<(Specified<TaggedRow>, Specified<FormedVector>)> {
    let mut supplied = Vec::new();
    for (matrix, vectors) in formed_cases() {
        let form = matrix.form();
        let preparation = library.lookup(form.preparation()).expect("every form is defined");
        let store = library.store_mut();
        for vector in vectors {
            let encoded = <List<Signed> as crate::Encoding>::encode(&vector, store).term();
            let prepared = Typed::assume(store.app(preparation, encoded));
            let prepared = Specified::new(prepared, vector);
            for row in matrix.rows() {
                supplied.push((Specified::value(row.clone(), store), prepared.clone()));
            }
        }
    }
    Ok(supplied)
}

/// Rows of entries, or vectors.
type Entries<'a> = &'a [&'a [i64]];

/// `values` as integers.
fn integers(values: &[i64]) -> Vec<Integer> {
    values.iter().map(|&value| Integer::from(value)).collect()
}

/// The columns of a matrix as rows.
fn transposed<T: Clone, const M: usize, const N: usize>(matrix: &[[T; N]; M]) -> [[T; M]; N] {
    std::array::from_fn(|column| std::array::from_fn(|row| matrix[row][column].clone()))
}

/// The dot product made with native operations, added up from the right.
fn dot<A: TermType, const N: usize>(
    add: &NativeFunction<A, Function<A, A>>,
    multiply: &NativeFunction<A, Function<A, A>>,
    zero: &A::Value,
    left: [A::Value; N],
    right: [A::Value; N],
) -> Result<A::Value, ReferenceOverflow> {
    left.into_iter()
        .zip(right)
        .rev()
        .try_fold(zero.clone(), |sum, (x, y)| add(multiply(x)?(y)?)?(sum))
}

/// The dot product of Church numerals, or an overflow of `u64`.
fn church_dot<const N: usize>(left: &[u64; N], right: &[u64; N]) -> Result<u64, ReferenceOverflow> {
    let sum =
        left.iter().zip(right).try_fold(0_u64, |sum, (x, y)| x.checked_mul(*y)?.checked_add(sum));
    sum.into_reference()
}

/// The dot product of binary numerals.
fn binary_dot<const N: usize>(left: &[Natural; N], right: &[Natural; N]) -> Natural {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

/// The dot product of signed integers.
fn integer_dot<const N: usize>(left: &[Integer; N], right: &[Integer; N]) -> Integer {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}
