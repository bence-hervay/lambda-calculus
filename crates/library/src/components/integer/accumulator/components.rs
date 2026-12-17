//! The accumulator's components, each its term and its native twin, and
//! the products every form of the matrix product is checked against.

use lambda_term::{Index, TermId, TermStore};

use super::{Accumulators, FormedMatrix, Preparation, Row, Rows, Top};
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, ternary, unary};
use crate::reference::{ReferenceOverflow, Specified};
use crate::typed::number::Church;
use crate::typed::{
    Accumulator, Boolean, DigitVector, FormedRows, Function, Function2, Function3, List, LookupRow,
    LookupVector, MultiplierVector, Pair, Prepared, PreparedVector, Signed, TabledVector, TermType,
    TernaryRow, TernaryVector, Typed,
};

/// The product of a matrix with a vector, row by row; a row longer than the
/// vector meets zeros, and one shorter ignores the rest of the vector.
pub(super) fn product(matrix: &[Vec<Integer>], vector: &[Integer]) -> Vec<Integer> {
    matrix.iter().map(|row| dot_product(row, vector)).collect()
}

/// The dot product of two vectors, as long as the shorter.
pub(super) fn dot_product(row: &[Integer], vector: &[Integer]) -> Integer {
    row.iter().zip(vector).map(|(w, x)| w * x).sum()
}

/// The whole product of a form, `term`.
pub(super) fn whole(term: TermId) -> Specified<Rows> {
    Specified::new(
        Typed::assume(term),
        binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
    )
}

/// The preparation of a vector of a form, `term`: what it prepares is the
/// vector, for the row of the same form.
pub(super) fn preparation<V: TermType<Value = Vec<Integer>>>(
    term: TermId,
) -> Specified<Preparation<V>> {
    Specified::new(Typed::assume(term), unary(|vector: Vec<Integer>| vector))
}

/// The row of a form, `term`, written as `R`, on a vector prepared for it.
pub(super) fn row_on<R, V>(term: TermId) -> Specified<Function2<R, V, Signed>>
where
    R: TermType<Value = Vec<Integer>>,
    V: TermType<Value = Vec<Integer>>,
{
    Specified::new(
        Typed::assume(term),
        binary(|row: Vec<Integer>, vector: Vec<Integer>| dot_product(&row, &vector)),
    )
}

impl Accumulators {
    /// The names of the components, in the order of their definitions.
    pub const NAMES: [&'static str; 38] = [
        "accumulator_value",
        "accumulator_zero",
        "accumulator_add",
        "accumulator_subtract",
        "accumulator_prepare",
        "accumulator_add_prepared",
        "accumulator_subtract_prepared",
        "accumulator_prepared_vector",
        "accumulator_weight",
        "accumulator_row",
        "accumulator_rows",
        "accumulator_plain_vector",
        "accumulator_plain_row",
        "accumulator_plain_rows",
        "accumulator_multiplier",
        "accumulator_dot",
        "accumulator_multiplier_vector",
        "accumulator_multiplier_row",
        "accumulator_multiplier_rows",
        "accumulator_drop_digits",
        "accumulator_top",
        "accumulator_tabled_vector",
        "accumulator_tabled_row",
        "accumulator_tabled_rows",
        "accumulator_digit_vector",
        "accumulator_digit_row",
        "accumulator_digit_rows",
        "accumulator_lookup_vector",
        "accumulator_lookup_row",
        "accumulator_lookup_rows",
        "accumulator_lookup_wide_row",
        "accumulator_lookup_wide_rows",
        "accumulator_ternary_row",
        "accumulator_ternary_four_vector",
        "accumulator_ternary_four_rows",
        "accumulator_ternary_five_vector",
        "accumulator_ternary_five_rows",
        "accumulator_apply",
    ];

    /// Zero, as the end that stands for zeros.
    #[must_use]
    pub fn zero(&self) -> Specified<Accumulator> {
        Specified::new(Typed::assume(self.zero), Integer::zero())
    }

    /// `acc + x`, for an integer as it is: two bits of `x` a step, a carry
    /// added to the bits still to come. The cost is in the bits of `x`.
    #[must_use]
    pub fn add(&self) -> Specified<Function2<Accumulator, Signed, Accumulator>> {
        Specified::new(
            Typed::assume(self.add),
            binary(|accumulator: Integer, x: Integer| accumulator + x),
        )
    }

    /// `acc − x`, for an integer as it is.
    #[must_use]
    pub fn subtract(&self) -> Specified<Function2<Accumulator, Signed, Accumulator>> {
        Specified::new(
            Typed::assume(self.subtract),
            binary(|accumulator: Integer, x: Integer| accumulator - x),
        )
    }

    /// The accumulator as an integer, in one pass from the top.
    #[must_use]
    pub fn value(&self) -> Specified<Function<Accumulator, Signed>> {
        Specified::new(Typed::assume(self.value), unary(|accumulator: Integer| accumulator))
    }

    /// An integer prepared for adding: see [`Prepared`].
    #[must_use]
    pub fn prepare(&self) -> Specified<Function<Signed, Prepared>> {
        Specified::new(Typed::assume(self.prepare), unary(|x: Integer| x))
    }

    /// `acc + x`, for a prepared `x`: one step a digit of `x`.
    #[must_use]
    pub fn add_prepared(&self) -> Specified<Function2<Prepared, Accumulator, Accumulator>> {
        Specified::new(
            Typed::assume(self.add_prepared),
            binary(|x: Integer, accumulator: Integer| accumulator + x),
        )
    }

    /// `acc − x`, for a prepared `x`.
    #[must_use]
    pub fn subtract_prepared(&self) -> Specified<Function2<Prepared, Accumulator, Accumulator>> {
        Specified::new(
            Typed::assume(self.subtract_prepared),
            binary(|x: Integer, accumulator: Integer| accumulator - x),
        )
    }

    /// `acc + w·x`: `accumulator_weight w` is compiled once, by the value
    /// of `w`, into the additions of the multiples of a prepared `x` it
    /// needs. Past sixteen bits it reads the digits of `w` as it is
    /// applied, as the [multiplier](Self::multiplier) does.
    #[must_use]
    pub fn weight(&self) -> Specified<Function3<Signed, Prepared, Accumulator, Accumulator>> {
        Specified::new(
            Typed::assume(self.weight),
            ternary(|w: Integer, x: Integer, accumulator: Integer| accumulator + &w * &x),
        )
    }

    /// A vector prepared for [`row`](Self::row): every activation
    /// [prepared](Self::prepare), each field computed when a row first asks
    /// for it, and the vector as it is, for the rows that multiply
    /// integers.
    #[must_use]
    pub fn prepared_vector(&self) -> Specified<Preparation<PreparedVector>> {
        preparation(self.prepared_vector)
    }

    /// A row on a [prepared vector](Self::prepared_vector): `accumulator_row
    /// row`, kept, has compiled every weight once into the additions of the
    /// multiples of its activation that its digits ask for. A row with at
    /// most one weight that is not zero multiplies integers instead. A row
    /// longer than the vector meets zeros.
    #[must_use]
    pub fn row(&self) -> Specified<Row<PreparedVector>> {
        row_on(self.row)
    }

    /// The product of a matrix with a vector: [`row`](Self::row) mapped
    /// over one [preparation](Self::prepared_vector) of the vector.
    /// `accumulator_rows m`, kept, has compiled the rows of `m` once.
    #[must_use]
    pub fn rows(&self) -> Specified<Rows> {
        whole(self.rows)
    }

    /// A vector prepared for [`lookup_row`](Self::lookup_row): every
    /// activation with a table of its multiples by the magnitudes below
    /// 64, each entry built the first time a row asks for it.
    #[must_use]
    pub fn lookup_vector(&self) -> Specified<Preparation<LookupVector<3>>> {
        preparation(self.lookup_vector)
    }

    /// A row of lookups on a [vector of tables](Self::lookup_vector): every
    /// weight adds the entries its two digits name, the low digit's into an
    /// accumulator of units and the high digit's into one of sixty-fours,
    /// and the two are read back at the end. The row is written natively
    /// ([`LookupRow`]), and nothing of it is compiled.
    #[must_use]
    pub fn lookup_row(&self) -> Specified<Function2<LookupRow<3, 2>, LookupVector<3>, Signed>> {
        row_on(self.lookup_row)
    }

    /// The product of a matrix of rows of lookups with a vector:
    /// [`lookup_row`](Self::lookup_row) mapped over one
    /// [preparation](Self::lookup_vector) of the vector.
    #[must_use]
    pub fn lookup_rows(
        &self,
    ) -> Specified<Function2<List<LookupRow<3, 2>>, List<Signed>, List<Signed>>> {
        Specified::new(
            Typed::assume(self.lookup_rows),
            binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
        )
    }

    /// A wide row of lookups on a [vector of tables](Self::lookup_vector):
    /// every weight adds the entries its three signed digits of six bits
    /// name, each into an accumulator of its own, and the three are read
    /// back at the end. The row is written natively ([`LookupRow`]), and
    /// nothing of it is compiled.
    #[must_use]
    pub fn lookup_wide_row(
        &self,
    ) -> Specified<Function2<LookupRow<3, 3>, LookupVector<3>, Signed>> {
        row_on(self.lookup_wide_row)
    }

    /// The product of a matrix of wide rows of lookups with a vector:
    /// [`lookup_wide_row`](Self::lookup_wide_row) mapped over one
    /// [preparation](Self::lookup_vector) of the vector.
    #[must_use]
    pub fn lookup_wide_rows(
        &self,
    ) -> Specified<Function2<List<LookupRow<3, 3>>, List<Signed>, List<Signed>>> {
        Specified::new(
            Typed::assume(self.lookup_wide_rows),
            binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
        )
    }

    /// A vector prepared for [`ternary_row`](Self::ternary_row) in blocks
    /// of `K`, four or five: every block of `K` activations, the last
    /// padded with zeros, with a table of its 3ᴷ sums with the signs of a
    /// pattern, each entry built the first time a row asks for it.
    #[must_use]
    pub fn ternary_vector<const K: usize>(&self) -> Specified<Preparation<TernaryVector<K>>> {
        preparation(self.ternary_block::<K>()[0])
    }

    /// A row of ternary blocks on a [vector of tables](Self::ternary_vector)
    /// in blocks of `K`, four or five: every block of `K` weights adds or
    /// takes away the entry its pattern names, and the accumulator is read
    /// back at the end. The row is written natively ([`TernaryRow`]),
    /// nothing of it is compiled, and it is the same term for every `K`.
    #[must_use]
    pub fn ternary_row<const K: usize>(
        &self,
    ) -> Specified<Function2<TernaryRow<K>, TernaryVector<K>, Signed>> {
        let _ = self.ternary_block::<K>();
        row_on(self.ternary_row)
    }

    /// The product of a matrix of rows of ternary blocks of `K`, four or
    /// five, with a vector: [`ternary_row`](Self::ternary_row) mapped over
    /// one [preparation](Self::ternary_vector) of the vector.
    #[must_use]
    pub fn ternary_rows<const K: usize>(
        &self,
    ) -> Specified<Function2<List<TernaryRow<K>>, List<Signed>, List<Signed>>> {
        Specified::new(
            Typed::assume(self.ternary_block::<K>()[1]),
            binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
        )
    }

    /// The preparation and the whole product of the ternary blocks of
    /// `K`, which the library has for four and five only.
    fn ternary_block<const K: usize>(&self) -> [TermId; 2] {
        const {
            assert!(K == 4 || K == 5, "the library has ternary blocks of four and of five");
        };
        if K == 4 {
            [self.ternary_four_vector, self.ternary_four_rows]
        } else {
            [self.ternary_five_vector, self.ternary_five_rows]
        }
    }

    /// The product of a matrix held in any form with a vector:
    /// `accumulator_apply m v` maps the rows of `m`, each made by its form's
    /// row, over one preparation of `v` by its form's preparation
    /// ([`FormedMatrix`]). The whole product of every form is this product
    /// of the pair of its preparation and its row mapped over the matrix,
    /// `λk. k prepare (map row m)`; a matrix held in a form has its rows
    /// made already, so that what applies it never names the form.
    #[must_use]
    pub fn apply(&self) -> Specified<Function2<FormedRows, List<Signed>, List<Signed>>> {
        Specified::new(
            Typed::assume(self.apply),
            binary(|matrix: FormedMatrix, vector: Vec<Integer>| matrix.product(&vector)),
        )
    }

    /// The vector as it is, for [`plain_row`](Self::plain_row): nothing is
    /// prepared.
    #[must_use]
    pub fn plain_vector(&self) -> Specified<Preparation<List<Signed>>> {
        preparation(self.plain_vector)
    }

    /// A row that multiplies integers: `accumulator_plain_row row`, kept,
    /// has made every weight that is not zero a multiplication of
    /// integers; a zero weight does not read its activation.
    #[must_use]
    pub fn plain_row(&self) -> Specified<Row<List<Signed>>> {
        row_on(self.plain_row)
    }

    /// The product of a matrix with a vector, as [`rows`](Self::rows)
    /// computes it, for a matrix of a few rows: [`plain_row`](Self::plain_row)
    /// mapped over the vector as it is, which too few rows read to pay
    /// for preparing it.
    #[must_use]
    pub fn plain_rows(&self) -> Specified<Rows> {
        whole(self.plain_rows)
    }

    /// A vector prepared for [`tabled_row`](Self::tabled_row): every
    /// activation with a table of its multiples by the magnitudes below
    /// 256, an entry built when a row first asks for it.
    #[must_use]
    pub fn tabled_vector(&self) -> Specified<Preparation<TabledVector>> {
        preparation(self.tabled_vector)
    }

    /// A row on a [tabled vector](Self::tabled_vector): a weight below 256
    /// is one addition of its entry.
    #[must_use]
    pub fn tabled_row(&self) -> Specified<Row<TabledVector>> {
        row_on(self.tabled_row)
    }

    /// The product of a matrix with a vector, as [`rows`](Self::rows)
    /// computes it, for long columns: every activation keeps a table of its
    /// multiples by the magnitudes below 256, each built when a row first
    /// asks for it, so that such a weight is one addition of its entry.
    /// An entry costs a few additions to build and is kept for the whole
    /// product, so the table pays where a column holds each magnitude
    /// several times: thousands of rows, not tens.
    #[must_use]
    pub fn tabled_rows(&self) -> Specified<Rows> {
        whole(self.tabled_rows)
    }

    /// A vector prepared for [`digit_row`](Self::digit_row): every
    /// activation with a table of its multiples by the magnitudes 0 to 32,
    /// once for adding and once for subtracting, an entry built when a row
    /// first asks for it.
    #[must_use]
    pub fn digit_vector(&self) -> Specified<Preparation<DigitVector>> {
        preparation(self.digit_vector)
    }

    /// A row on a [digit vector](Self::digit_vector): a weight below 2,081
    /// is at most two additions of entries.
    #[must_use]
    pub fn digit_row(&self) -> Specified<Row<DigitVector>> {
        row_on(self.digit_row)
    }

    /// The product of a matrix with a vector, as [`rows`](Self::rows)
    /// computes it, for wide weights: a weight's magnitude is two signed
    /// digits of six bits, and every activation keeps a table of its
    /// multiples by the magnitudes 0 to 32, each entry built when a row
    /// first asks for it, so that a weight below 2,081 is at most two
    /// additions of entries. The tables are kept for the whole product.
    #[must_use]
    pub fn digit_rows(&self) -> Specified<Rows> {
        whole(self.digit_rows)
    }

    /// `acc + x·y`, for two integers as they are: `accumulator_multiplier
    /// x`, kept, has prepared `x` once, and reads `y` two bits a digit,
    /// adding the multiple of `x` each digit asks for.
    #[must_use]
    pub fn multiplier(&self) -> Specified<Function3<Signed, Signed, Accumulator, Accumulator>> {
        Specified::new(
            Typed::assume(self.multiplier),
            ternary(|x: Integer, y: Integer, accumulator: Integer| accumulator + &x * &y),
        )
    }

    /// The dot product of two vectors, as long as the shorter:
    /// `accumulator_dot u`, kept, has made every entry of `u` a
    /// [multiplier](Self::multiplier) once, for every vector it is applied
    /// to. A zero of `u` adds nothing, and the entry of `v` it meets is not
    /// read. `map (accumulator_dot v) m` is the product of a matrix of
    /// computed numbers with a vector.
    #[must_use]
    pub fn dot(&self) -> Specified<Function2<List<Signed>, List<Signed>, Signed>> {
        Specified::new(
            Typed::assume(self.dot),
            binary(|u: Vec<Integer>, v: Vec<Integer>| dot_product(&u, &v)),
        )
    }

    /// A vector prepared for [`multiplier_row`](Self::multiplier_row):
    /// every activation made a [multiplier](Self::multiplier), as
    /// [`dot`](Self::dot) makes its first vector.
    #[must_use]
    pub fn multiplier_vector(&self) -> Specified<Preparation<MultiplierVector>> {
        preparation(self.multiplier_vector)
    }

    /// A row on a [multiplier vector](Self::multiplier_vector): every
    /// weight read by its digits, as it is, and nothing compiled. A zero
    /// activation does not read its weight.
    #[must_use]
    pub fn multiplier_row(&self) -> Specified<Row<MultiplierVector>> {
        row_on(self.multiplier_row)
    }

    /// The product of a matrix with a vector, as [`rows`](Self::rows)
    /// computes it, for a matrix of computed numbers, every entry of which
    /// is used once: [`multiplier_row`](Self::multiplier_row) mapped over
    /// one [preparation](Self::multiplier_vector) of the vector, which is
    /// `map (accumulator_dot v) m` with the multipliers made once.
    #[must_use]
    pub fn multiplier_rows(&self) -> Specified<Rows> {
        whole(self.multiplier_rows)
    }

    /// `pair ⌊acc / 4^j⌋ (acc mod 4^j ≠ 0)`, for a Church numeral `j`: the
    /// accumulator without its `j` lowest digits, read back, and whether
    /// any of them was not zero. Rounding needs no more of the low digits,
    /// and they are only looked at: a dropped digit costs a little over
    /// half of one read back.
    #[must_use]
    pub fn drop_digits(&self) -> Specified<Function2<Church, Accumulator, Pair<Signed, Boolean>>> {
        Specified::new(
            Typed::assume(self.drop_digits),
            binary(|digits: u64, accumulator: Integer| {
                let places =
                    digits.checked_mul(2).ok_or(ReferenceOverflow { native_type: "u64" })?;
                let quotient = accumulator.shift_right_floored(places);
                let exact = quotient.shift_left(places) == accumulator;
                Ok::<_, ReferenceOverflow>((quotient, !exact))
            }),
        )
    }

    /// `pair t (pair c s)`, for a Church numeral `k`: the top `k` bits `t`
    /// of the magnitude of the accumulator, the number `c` of its bits below
    /// them, and whether any of those is not zero. A number of `k` bits or
    /// fewer is its own top, with nothing below. It is what rounding to `k`
    /// bits needs without knowing the length first; where the length is
    /// known, [`drop_digits`](Self::drop_digits) costs less a digit: a digit
    /// below the top costs about one and a half read back, and a digit of
    /// the top about two and a half.
    #[must_use]
    pub fn top(&self) -> Specified<Top> {
        Specified::new(
            Typed::assume(self.top),
            binary(|bits: u64, accumulator: Integer| {
                let magnitude = accumulator.magnitude();
                let below = magnitude.bit_length().saturating_sub(bits);
                let top = &magnitude >> below;
                let sticky = &top << below != magnitude;
                (top, (Natural::from(below), sticky))
            }),
        )
    }

    /// `λx acc. accumulator_add_prepared (accumulator_prepare x) acc`, and
    /// the same with the subtraction: how a prepared integer is checked,
    /// since it has no encoding to compare.
    pub(super) fn prepared_and(
        &self,
        operation: TermId,
        store: &mut TermStore,
    ) -> Specified<Function2<Signed, Accumulator, Accumulator>> {
        let x = store.var(Index::new(1));
        let accumulator = store.var(Index::ZERO);
        let prepared = store.app(self.prepare, x);
        let applied = store.app(operation, prepared);
        let body = store.app(applied, accumulator);
        let inner = store.abs(body);
        let term = store.abs(inner);
        let adds = operation == self.add_prepared;
        Specified::new(
            Typed::assume(term),
            binary(
                move |x: Integer, accumulator: Integer| {
                    if adds { accumulator + x } else { accumulator - x }
                },
            ),
        )
    }
}
