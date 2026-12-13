//! The accumulator: integers in base four for adding up many products of
//! small numbers, which is what a layer of a model does.
//!
//! An [`Accumulator`] is an integer in two's complement, least significant
//! digit first, with digits from 0 to 3 and an end that carries the sign.
//! The sum of integers in sign and magnitude (`integer_add`) has to find
//! which of two magnitudes is larger before it knows the sign of a mixed
//! sum, and so walks the longer number however short the other is. In two's
//! complement the sign is the end, reached only by a carry that runs that
//! far: adding a number walks that number's digits and stops where its
//! carry dies, whatever the length of the accumulator. The laws state this:
//! the cost of adding an eight-bit number into accumulators of every
//! length is one constant.
//!
//! # Preparing what is added many times
//!
//! An activation is added into the accumulator of every row of a matrix.
//! [`Accumulators::prepare`] turns it once into functions, one set per
//! digit: each knows its digit, and the carry is the choice of the function
//! called on the next digit. Adding a prepared integer is then one dispatch
//! on the accumulator's digit per two bits of the integer, with nothing
//! left to take apart. The functions are made when they are first used, and
//! twice and three times the integer only for a weight with a digit two or
//! three.
//!
//! Two ways in, on the same accumulator:
//!
//! * by name: [`add`](Accumulators::add) and
//!   [`subtract`](Accumulators::subtract) take an integer as it is, and
//!   read its bits as they go;
//! * prepared: [`prepare`](Accumulators::prepare) once, then
//!   [`add_prepared`](Accumulators::add_prepared) and
//!   [`subtract_prepared`](Accumulators::subtract_prepared) as often as the
//!   integer is added. A weight that is −1, 0 or 1 is one of these or
//!   nothing; any other weight is [`weight`](Accumulators::weight), compiled
//!   once by its value.
//!
//! [`value`](Accumulators::value) reads an accumulator back as an integer.
//!
//! ```
//! use lambda_library::{Integer, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let accumulator = components.integer.accumulator;
//! let store = library.store_mut();
//! // 0 + 100 − (−27) + 3 × 5, the activations prepared once.
//! let prepared = |x: i64, store: &mut _| accumulator.prepare().apply_to(Integer::from(x), store);
//! let (hundred, minus_27, five) = (prepared(100, store), prepared(-27, store), prepared(5, store));
//! let sum = accumulator.add_prepared().apply(&hundred, store).apply(&accumulator.zero(), store);
//! let sum = accumulator.subtract_prepared().apply(&minus_27, store).apply(&sum, store);
//! let three = accumulator.weight().apply_to(Integer::from(3), store);
//! let sum = three.apply(&five, store).apply(&sum, store);
//! let read = accumulator.value().apply(&sum, store);
//! assert_eq!(read.reference(), Ok(&Integer::from(142)));
//! assert_eq!(library.evaluate(read.term(), Fuel::steps(10_000)), Ok(Integer::from(142)));
//! # Ok::<(), lambda_library::Error>(())
//! ```
//!
//! # Rows
//!
//! [`rows`](Accumulators::rows) is the product of a matrix with vectors:
//! `accumulator_rows m` compiles every row once, and the function it
//! returns prepares each vector once for all the rows. A weight below
//! sixteen becomes the function of its two digits, found by a tree over its
//! four bits when the row is compiled; bits four to fifteen go into a
//! second accumulator that counts sixteens, and a larger weight is read
//! by its digits, as the multiplier reads a number. A row with at most one
//! weight that is not zero,
//! and every row of a matrix of fewer than eight rows, is multiplied and
//! added as integers instead: there is nothing to add up, or too few rows
//! read the vector to pay for preparing it. Each row is read back once.
//!
//! [`tabled_rows`](Accumulators::tabled_rows) computes the same product for
//! long columns: every activation keeps a table of its multiples by the
//! magnitudes below 256, an entry built the first time a row asks for it
//! from the entry of a quarter of its magnitude, so that a weight is one
//! addition. It costs one addition a weight and the building of the
//! entries a column uses, so it pays where a column holds each magnitude
//! several times over; and the tables live as long as the product.
//!
//! [`digit_rows`](Accumulators::digit_rows) computes it for wide weights:
//! a weight's magnitude is read as two signed digits of six bits, from −32
//! to 32 each, and every activation keeps a table of its multiples by the
//! magnitudes 0 to 32, once prepared for adding and once for subtracting,
//! each entry built when a row first asks for it. A weight is then at most
//! two additions of entries, one into an accumulator of units and one into
//! one of sixty-fours, found by three choices each; a weight of 2,081 or
//! more is read by its digits instead. Which of the three suits a matrix,
//! measured with the rows compiled once and the vector prepared once for
//! all of them, on rows drawn and quantised as a released model's are:
//!
//! * weights of twelve bits: [`digit_rows`](Accumulators::digit_rows), from
//!   a fifth cheaper than [`rows`](Accumulators::rows) at 192 rows to over
//!   a third at tens of thousands;
//! * weights of nine bits, at a few hundred to a few thousand rows:
//!   [`digit_rows`](Accumulators::digit_rows), an eighth to a sixth
//!   cheaper, but [`rows`](Accumulators::rows) at 192 rows and below, where
//!   a column's table is used too few times to pay for itself;
//! * weights of nine bits at tens of thousands of rows, as in a
//!   classifier: [`tabled_rows`](Accumulators::tabled_rows), whose single
//!   addition a weight then costs less than two;
//! * fewer than eight rows, or memory that is short:
//!   [`rows`](Accumulators::rows), which keeps no tables: at 576 rows the
//!   tables of digits keep about three times the survivors of rows, the
//!   tables of magnitudes eight times.
//!
//! Compiled again for every vector, the tables of digits gain less, about a
//! sixth on twelve-bit weights at 576 rows, since reading the digits costs
//! more than compiling a row.
//!
//! # Products of computed numbers
//!
//! A product of two numbers that are both computed, as in attention, has
//! no weight to compile, but one of the two is usually used many times: a
//! query against every key, a value against the weight of every position.
//! [`multiplier`](Accumulators::multiplier) prepares that one once, and
//! reads the other by its digits, two bits at a time: each digit adds the
//! multiple of the prepared number it asks for and moves one digit up the
//! accumulator. A product costs about the bits of one number times the
//! digits of the other, and nothing in the length of the accumulator.
//! [`dot`](Accumulators::dot) makes every entry of its first vector a
//! multiplier once, for every vector it is applied to; a zero of it adds
//! nothing, and the entry it meets is not read. A matrix of computed
//! numbers times a vector is `map (accumulator_dot v) m`: on the operands
//! of stories260K's attention, drawn 64 wide, it costs about six sevenths
//! of what [`rows`](Accumulators::rows) costs for the scores, whose rows it
//! does not compile, and about two thirds for the weighted values, where a
//! position whose weight is zero is skipped without reading its values.
//!
//! The text is generated ([`definitions`]): the functions of the sixteen
//! values and of the four digits differ only in a digit or a carry.
//!
//! # What lost
//!
//! Measured on random matrices of 64 rows before this form was chosen, in
//! the order of how much they lost:
//!
//! * every row on the prepared vector, however few rows: small matrices,
//!   whose vectors are prepared for two or four rows and whose rows are
//!   read back after a handful of products, cost up to twice what the
//!   integers cost;
//! * a table of all the multiples of an activation, or of the signed sums
//!   of a group of activations (distributed arithmetic): the table costs
//!   more to build than 64 rows save; it pays from a few hundred rows on;
//! * Booth's recoding of a weight into the digits −2 to 2: more digits that
//!   are not zero than base four on random weights;
//! * digits of three or four bits: a dispatch among nine or seventeen
//!   alternatives costs more per bit than among five;
//! * carry-save sums, a count per bit plane, and grouping a row's weights
//!   by value: as many digit dispatches, and more state;
//! * one accumulator for what is added and one for what is subtracted:
//!   in two's complement the sign costs nothing to begin with;
//! * a sign and a magnitude in the accumulator: a dispatch on the sign at
//!   every addition;
//! * digits that go on for ever instead of an end: reading back needs to
//!   know where to stop;
//! * for a matrix of computed numbers, the vector compiled as a row once
//!   and every entry of the matrix prepared: an entry is used once, and
//!   preparing it costs more than reading it by its digits, twice as much
//!   in all on the operands of attention;
//! * a separate pass counting a row's weights before compiling it, and an
//!   accumulator for sixteens in every row whether a weight needs it or
//!   not: work at every row for what few rows use.

mod digits;
mod generate;
mod laws;
#[cfg(test)]
mod tests;

use lambda_reduce::Fuel;
use lambda_term::{Index, TermId, TermStore};

pub use self::generate::definitions;
use crate::components::{Checked, ComponentGroup, GroupSource, Listed, Naming, bind_definitions};
use crate::cost::law::Law;
use crate::encoding::accumulator::write_digits;
use crate::library::{Library, LoadError};
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, ternary, unary};
use crate::reference::{
    CheckOptions, Checkable, Disagreement, ReferenceOverflow, Sampled, Specified, Supply,
    check_supplied,
};
use crate::typed::number::{Binary, Church};
use crate::typed::{
    Accumulator, Boolean, Function, Function2, Function3, List, Pair, Prepared, Signed, TermType,
    Typed,
};

/// The accumulator's components: see the [module](self).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Accumulators {
    zero: TermId,
    add: TermId,
    subtract: TermId,
    value: TermId,
    prepare: TermId,
    add_prepared: TermId,
    subtract_prepared: TermId,
    weight: TermId,
    rows: TermId,
    multiplier: TermId,
    dot: TermId,
    drop_digits: TermId,
    top: TermId,
    tabled_rows: TermId,
    digit_rows: TermId,
}

/// The type of [`Accumulators::rows`]: a matrix of integers, then a
/// vector, to the vector of their products.
pub type Rows = Function2<List<List<Signed>>, List<Signed>, List<Signed>>;

/// The type of [`Accumulators::top`]: a count of bits, then an
/// accumulator, to its top bits, the count of the bits below them, and
/// whether any of those is not zero.
pub type Top = Function2<Church, Accumulator, Pair<Binary, Pair<Binary, Boolean>>>;

/// The product of a matrix with a vector, row by row; a row longer than the
/// vector meets zeros, and one shorter ignores the rest of the vector.
fn product(matrix: &[Vec<Integer>], vector: &[Integer]) -> Vec<Integer> {
    matrix.iter().map(|row| row.iter().zip(vector).map(|(w, x)| w * x).sum()).collect()
}

impl Accumulators {
    /// The names of the components, in the order of their definitions.
    pub const NAMES: [&'static str; 15] = [
        "accumulator_value",
        "accumulator_zero",
        "accumulator_add",
        "accumulator_subtract",
        "accumulator_prepare",
        "accumulator_add_prepared",
        "accumulator_subtract_prepared",
        "accumulator_weight",
        "accumulator_rows",
        "accumulator_multiplier",
        "accumulator_dot",
        "accumulator_drop_digits",
        "accumulator_top",
        "accumulator_tabled_rows",
        "accumulator_digit_rows",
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

    /// The product of a matrix with a vector: `accumulator_rows m` compiles
    /// the rows of `m` once, and prepares every vector it is given once for
    /// all of them. A row longer than the vector meets zeros.
    #[must_use]
    pub fn rows(&self) -> Specified<Rows> {
        Specified::new(
            Typed::assume(self.rows),
            binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
        )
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
        Specified::new(
            Typed::assume(self.tabled_rows),
            binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
        )
    }

    /// The product of a matrix with a vector, as [`rows`](Self::rows)
    /// computes it, for wide weights: a weight's magnitude is two signed
    /// digits of six bits, and every activation keeps a table of its
    /// multiples by the magnitudes 0 to 32, each entry built when a row
    /// first asks for it, so that a weight below 2,081 is at most two
    /// additions of entries. The tables are kept for the whole product.
    #[must_use]
    pub fn digit_rows(&self) -> Specified<Rows> {
        Specified::new(
            Typed::assume(self.digit_rows),
            binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
        )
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
            binary(|u: Vec<Integer>, v: Vec<Integer>| -> Integer {
                u.iter().zip(&v).map(|(x, y)| x * y).sum()
            }),
        )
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
    fn prepared_and(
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

/// The integers that prepared ones are made of in the checks: the samples,
/// and some that are longer than an accumulator's samples.
fn prepared_values() -> Vec<Integer> {
    [0, 1, -1, 2, -3, 6, -8, 11, 255, -256, 65_537].map(Integer::from).into()
}

/// The weights `accumulator_weight` is checked with: every digit below
/// sixteen, each level of four bits, and the digits read past sixteen bits.
fn weight_values() -> Vec<Integer> {
    [0, 1, -1, 2, 3, -5, 15, 16, -17, 255, 256, -1000, 65_535, 65_536, -70_000]
        .map(Integer::from)
        .into()
}

/// The matrices `accumulator_rows` is checked on: none, few rows (all
/// plain), and many rows with rows of every kind: zero, one weight, small
/// weights, weights of every level, negative ones, and a row that is longer
/// than most vectors.
fn sample_matrices() -> Vec<Vec<Vec<Integer>>> {
    let row = |weights: &[i64]| weights.iter().map(|&w| Integer::from(w)).collect::<Vec<_>>();
    let few = vec![row(&[1, -2, 0, 3]), row(&[0, 0, 7]), row(&[-300, 17, 0, 1, 2])];
    let many = vec![
        row(&[0, 0, 0]),
        row(&[0, 5]),
        row(&[1, -1, 0, 1, -1, 1]),
        row(&[3, 7, -15, 2, 0, 9]),
        row(&[16, -255, 100, 4]),
        row(&[256, -4097, 65_535, 1]),
        row(&[65_536, -1, -70_000, 2]),
        row(&[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
        row(&[]),
    ];
    vec![Vec::new(), few, many]
}

impl Sampled for Accumulator {
    /// The samples of integers, each with the fewest digits, and some
    /// integers with digits to spare: zeros above a positive one, threes
    /// above a negative one.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let canonical =
            [0, 1, -1, 2, -3, 6, -8, 11].map(|value| Specified::value(Integer::from(value), store));
        let spare =
            [(&[0, 0, 0][..], false, 0), (&[3, 3][..], true, -1), (&[1, 1, 0][..], false, 5)].map(
                |(digits, negative, value)| {
                    Specified::new(
                        Typed::assume(write_digits(digits, negative, store)),
                        Integer::from(value),
                    )
                },
            );
        canonical.into_iter().chain(spare).collect()
    }
}

impl ComponentGroup for Accumulators {
    const FAMILY: &'static str = "integer";

    const NAME: &'static str = "accumulator";

    const NAMING: Naming = Naming::Prefixed(&["accumulator"]);

    fn definitions() -> GroupSource {
        // The label every group of the standard library has, though no file
        // is behind it: the text says on its first lines that it is
        // generated, and by what.
        GroupSource {
            label: "integer/accumulator/definitions.lam".into(),
            text: definitions().into(),
        }
    }

    fn bind(library: &Library) -> Result<Self, LoadError> {
        let [
            value,
            zero,
            add,
            subtract,
            prepare,
            add_prepared,
            subtract_prepared,
            weight,
            rows,
            multiplier,
            dot,
            drop_digits,
            top,
            tabled_rows,
            digit_rows,
        ] = bind_definitions(library, &Self::definitions(), Self::NAMES)?;
        Ok(Self {
            zero,
            add,
            subtract,
            value,
            prepare,
            add_prepared,
            subtract_prepared,
            weight,
            rows,
            multiplier,
            dot,
            drop_digits,
            top,
            tabled_rows,
            digit_rows,
        })
    }

    fn listing(&self) -> Vec<Listed> {
        let listed =
            |name: &'static str, signature, term| Listed { name: name.into(), signature, term };
        vec![
            listed(Self::NAMES[0], <Function<Accumulator, Signed>>::signature(), self.value),
            listed(Self::NAMES[1], Accumulator::signature(), self.zero),
            listed(
                Self::NAMES[2],
                <Function2<Accumulator, Signed, Accumulator>>::signature(),
                self.add,
            ),
            listed(
                Self::NAMES[3],
                <Function2<Accumulator, Signed, Accumulator>>::signature(),
                self.subtract,
            ),
            listed(Self::NAMES[4], <Function<Signed, Prepared>>::signature(), self.prepare),
            listed(
                Self::NAMES[5],
                <Function2<Prepared, Accumulator, Accumulator>>::signature(),
                self.add_prepared,
            ),
            listed(
                Self::NAMES[6],
                <Function2<Prepared, Accumulator, Accumulator>>::signature(),
                self.subtract_prepared,
            ),
            listed(
                Self::NAMES[7],
                <Function3<Signed, Prepared, Accumulator, Accumulator>>::signature(),
                self.weight,
            ),
            listed(Self::NAMES[8], Rows::signature(), self.rows),
            listed(
                Self::NAMES[9],
                <Function3<Signed, Signed, Accumulator, Accumulator>>::signature(),
                self.multiplier,
            ),
            listed(
                Self::NAMES[10],
                <Function2<List<Signed>, List<Signed>, Signed>>::signature(),
                self.dot,
            ),
            listed(
                Self::NAMES[11],
                <Function2<Church, Accumulator, Pair<Signed, Boolean>>>::signature(),
                self.drop_digits,
            ),
            listed(Self::NAMES[12], <Top>::signature(), self.top),
            listed(Self::NAMES[13], <Rows>::signature(), self.tabled_rows),
            listed(Self::NAMES[14], <Rows>::signature(), self.digit_rows),
        ]
    }

    /// The operations on accumulators on the samples of their types; a
    /// prepared integer through what it adds and takes away; the
    /// operations on prepared integers and the compiled weights with
    /// prepared integers and weights supplied; the rows on supplied
    /// matrices of every kind; the multiplier and the dot product on the
    /// samples of their types.
    fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<Vec<Checked>, Disagreement> {
        let mut checked = Vec::new();
        let mut record = |name: &'static str, evaluations: Result<usize, Disagreement>| {
            let evaluations =
                evaluations.map_err(|disagreement| disagreement.in_component(name))?;
            checked.push(Checked { name: name.to_owned(), instantiation: Vec::new(), evaluations });
            Ok::<(), Disagreement>(())
        };
        record(Self::NAMES[0], Checkable::check_with(&self.value(), library, fuel, options))?;
        record(Self::NAMES[1], Checkable::check_with(&self.zero(), library, fuel, options))?;
        record(Self::NAMES[2], Checkable::check_with(&self.add(), library, fuel, options))?;
        record(Self::NAMES[3], Checkable::check_with(&self.subtract(), library, fuel, options))?;
        let mut through = 0;
        for operation in [self.add_prepared, self.subtract_prepared] {
            let composed = self.prepared_and(operation, library.store_mut());
            through += Checkable::check_with(&composed, library, fuel, options)
                .map_err(|disagreement| disagreement.in_component(Self::NAMES[4]))?;
        }
        record(Self::NAMES[4], Ok(through))?;
        let prepare = self.prepare();
        let prepared = move |library: &mut Library| -> Supply<(Specified<Prepared>,)> {
            let store = library.store_mut();
            Ok(prepared_values().into_iter().map(|x| (prepare.apply_to(x, store),)).collect())
        };
        record(
            Self::NAMES[5],
            check_supplied(&self.add_prepared(), prepared.clone(), library, fuel, options),
        )?;
        record(
            Self::NAMES[6],
            check_supplied(&self.subtract_prepared(), prepared, library, fuel, options),
        )?;
        let prepare = self.prepare();
        let weighed = move |library: &mut Library| {
            let store = library.store_mut();
            let mut supplied = Vec::new();
            for w in weight_values() {
                for x in [0, 1, -1, 6, -11, 300] {
                    let w = Specified::<Signed>::value(w.clone(), store);
                    supplied.push((w, prepare.apply_to(Integer::from(x), store)));
                }
            }
            Ok(supplied)
        };
        record(Self::NAMES[7], check_supplied(&self.weight(), weighed, library, fuel, options))?;
        let matrices = |library: &mut Library| -> Supply<(Specified<List<List<Signed>>>,)> {
            let store = library.store_mut();
            Ok(sample_matrices().into_iter().map(|m| (Specified::value(m, store),)).collect())
        };
        record(Self::NAMES[8], check_supplied(&self.rows(), matrices, library, fuel, options))?;
        record(Self::NAMES[9], Checkable::check_with(&self.multiplier(), library, fuel, options))?;
        record(Self::NAMES[10], Checkable::check_with(&self.dot(), library, fuel, options))?;
        record(
            Self::NAMES[11],
            Checkable::check_with(&self.drop_digits(), library, fuel, options),
        )?;
        record(Self::NAMES[12], Checkable::check_with(&self.top(), library, fuel, options))?;
        record(
            Self::NAMES[13],
            Checkable::check_with(&self.tabled_rows(), library, fuel, options),
        )?;
        record(Self::NAMES[14], Checkable::check_with(&self.digit_rows(), library, fuel, options))?;
        Ok(checked)
    }

    fn laws(&self) -> Vec<Law> {
        laws::laws(self).into_iter().map(Law::from).collect()
    }
}
