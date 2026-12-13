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
//! weight that is not zero is multiplied and added as integers instead:
//! there is nothing to add up. Each row is read back once.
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
//! more is read by its digits instead.
//!
//! [`multiplier_rows`](Accumulators::multiplier_rows) computes it with
//! nothing compiled: every activation is made a
//! [multiplier](Accumulators::multiplier) once, and every weight is read by
//! its digits against it, as `map (accumulator_dot v) m` does. It is the
//! form for a matrix of computed numbers, each entry of which is used once,
//! and the one that keeps least alive.
//!
//! [`lookup_rows`](Accumulators::lookup_rows) computes it with nothing
//! compiled as beta-steps: every activation keeps a table of its multiples
//! by the magnitudes below 64, and a row is written natively, every weight
//! as the paths of its two signed digits of six bits into the table of its
//! activation ([`LookupRow`]). A weight is two additions of entries, one
//! into an accumulator of units and one into one of sixty-fours; a row is
//! a node a weight past the weights it shares with every other row, a
//! third of what a list of integers is.
//! [`lookup_wide_rows`](Accumulators::lookup_wide_rows) reads weights past
//! twelve bits on the same tables, as three signed digits of six: a third
//! addition of an entry where the third digit is not zero, into an
//! accumulator of its own.
//!
//! [`ternary_rows`](Accumulators::ternary_rows) does the same for weights
//! −1, 0 and 1, by blocks: every block of four activations (or five) keeps
//! a table of its sums with the signs of a pattern, and a row is written
//! natively, every block of weights as the path of its pattern into the
//! table of its block of activations ([`TernaryRow`]). A block of weights
//! is one addition of an entry, and a row a node a block past the blocks
//! it shares with every other row.
//!
//! [`plain_rows`](Accumulators::plain_rows) multiplies and adds integers in
//! every row, on the vector as it is: for a matrix of a few rows, which
//! read the vector too few times to pay for preparing it. The integers'
//! product of the matrices (`integer_matrix_apply`) is it below eight rows
//! and [`rows`](Accumulators::rows) from eight on.
//!
//! # Pieces
//!
//! Every form of the product comes in the same three pieces, named by its
//! [`ProductForm`]: a preparation of the vector
//! ([`prepared_vector`](Accumulators::prepared_vector),
//! [`plain_vector`](Accumulators::plain_vector),
//! [`tabled_vector`](Accumulators::tabled_vector),
//! [`digit_vector`](Accumulators::digit_vector),
//! [`multiplier_vector`](Accumulators::multiplier_vector),
//! [`lookup_vector`](Accumulators::lookup_vector),
//! [`ternary_vector`](Accumulators::ternary_vector)), a row on a
//! prepared vector ([`row`](Accumulators::row) and the like), and the whole
//! product, which is exactly the two composed: the rows, each compiled
//! once, mapped over one preparation of the vector,
//!
//! ```text
//! λm. (λrows v. (λp. map (λr. r p) rows) (prepare v)) (map row m)
//! ```
//!
//! A run that reduces the preparation once and then every row on it, each
//! a root of a session of the machine, reduces the term itself, and takes
//! the beta-steps of the whole less those of its two maps and of applying
//! each row: a test checks this on every form. A prepared vector has a type
//! of its own in each form, so that the row of one form is not run on
//! another's preparation; the plain form prepares nothing, and its rows run
//! on the vector as it is.
//!
//! A matrix is held in a form as a [`FormedMatrix`]: the form, chosen when
//! the weights are encoded, and the rows, whose term is the pair of the
//! form's preparation and the rows, each in the form's own encoding
//! ([`ProductForm::encode_row`]) and made by the form's row
//! ([`ProductForm::make_row`]). [`apply`](Accumulators::apply) is its
//! product with a vector, one definition for every form: the whole product
//! of a form is `apply` of the pair of its preparation and its row mapped
//! over the matrix, and costs that map more than the held matrix does.
//!
//! # Which form
//!
//! A whole model's rows cannot all be kept compiled, so in a real run a
//! row is entered for its product with one vector and given up after: the
//! vector's tables are built once a product, and a form that compiles its
//! rows compiles them again for every vector. There, on weights of twelve
//! bits at the shapes of `SmolLM2` (576 to 49,152 rows of 576 and 576 rows of
//! 1,536, activations of ten and twelve bits),
//! [`lookup_rows`](Accumulators::lookup_rows) is the cheapest form: at 576
//! rows about three fifths of what
//! [`multiplier_rows`](Accumulators::multiplier_rows) and
//! [`digit_rows`](Accumulators::digit_rows) cost, and a little less at
//! more rows, since a column's table costs what some seventy of its
//! weights do. Of the splits of twelve bits, two signed digits of six
//! beat two unsigned ones by a thirtieth at 576 rows and less at more;
//! three digits of four by a thirteenth at 576 rows and a sixth at 49,152,
//! whose cheaper tables do not pay for a third addition a weight; and one
//! table of all twelve bits costs more than twice as much, its tables more
//! than its rows. Digits written as items of the row of their own cost a
//! twenty-third more, and two nodes a weight past what rows share instead
//! of one. The tables keep the most alive of the forms that compile
//! nothing, about twenty times what the multipliers keep at 576 rows.
//!
//! Past twelve bits, on the weights of `SmolLM2-360M` quantised to fourteen
//! (960 to 49,152 rows of 960 and 960 rows of 2,560, activations of ten
//! bits), [`lookup_wide_rows`](Accumulators::lookup_wide_rows) keeps the
//! same tables and reads a weight as three signed digits of six. Of the
//! splits measured it keeps the least alive at every shape, from a little
//! less to a third of what two digits of seven or of six and eight keep on
//! their tables of eight bits, and its beta-steps are within two percent
//! of the cheapest split at every shape and the fewest at two of the four:
//! a third digit is rarely needed, and when it is, it costs one more entry
//! added, where the others' tables are four times as large.
//! On the matrices of `BitNet` b1.58 2B itself (2,560 and 6,912 rows of
//! 2,560 and 2,560 rows of 6,912, two fifths to a half of their weights
//! zero, activations of eight bits),
//! [`ternary_rows`](Accumulators::ternary_rows) in blocks of four takes
//! a little under two fifths of the beta-steps of the lookup form and
//! about half its time, and keeps about four times as much alive at its
//! peak: a block's table holds up to 81 sums, where the lookup form builds
//! one entry a column for weights of magnitude one. On weights drawn as
//! that model's are, from 640 rows up, blocks of four cost from about a
//! third to a half of what the lookups, the rows and the multipliers do,
//! the least at the most rows, since a column's share of its block's table
//! costs what some hundred and sixty of its weights do.
//! Blocks of five cost about a twentieth less over a layer, and less still
//! at 6,912 rows, but keep more than twice as much alive at their peak;
//! blocks of three cost about a sixth more, and blocks of six cost more at
//! 640 rows and keep five times as much alive. Blocks of four are the
//! ternary form.
//!
//! Which form suits a matrix whose rows are kept compiled, measured with the
//! rows compiled once and the vector prepared once for all of them, on rows
//! drawn and quantised as a released model's are:
//!
//! * weights of twelve bits: [`digit_rows`](Accumulators::digit_rows), from
//!   a fifth cheaper than [`rows`](Accumulators::rows) at 192 rows to over
//!   a third at tens of thousands, and at 576 rows two fifths cheaper than
//!   [`multiplier_rows`](Accumulators::multiplier_rows);
//! * weights of nine bits, at a few hundred to a few thousand rows:
//!   [`digit_rows`](Accumulators::digit_rows), an eighth to a sixth
//!   cheaper, but [`rows`](Accumulators::rows) at 192 rows and below, where
//!   a column's table is used too few times to pay for itself;
//! * weights of nine bits at tens of thousands of rows, as in a
//!   classifier: [`tabled_rows`](Accumulators::tabled_rows), whose single
//!   addition a weight then costs less than two;
//! * a matrix of computed numbers, as attention's keys and values are:
//!   [`multiplier_rows`](Accumulators::multiplier_rows), since an entry used
//!   once does not pay for compiling it;
//! * memory that is short: [`rows`](Accumulators::rows), which keeps no
//!   tables, or [`multiplier_rows`](Accumulators::multiplier_rows), which
//!   keeps no compiled rows either: at 576 rows the tables of digits keep
//!   about three times the survivors of rows, the tables of magnitudes
//!   eight times, and the multipliers a seventh.
//!
//! Compiled again for every vector, the tables of digits gain less, since
//! reading the digits costs more than compiling a row: on twelve-bit
//! weights at 576 rows, a sixth to a fifth less than
//! [`rows`](Accumulators::rows) and a twentieth to a tenth less than
//! [`multiplier_rows`](Accumulators::multiplier_rows), which compiles
//! nothing, for activations of twelve to fourteen bits.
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
//! numbers times a vector is `map (accumulator_dot v) m`, which
//! [`multiplier_rows`](Accumulators::multiplier_rows) is in its pieces: on the operands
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
mod form;
mod generate;
mod laws;
mod lookup;
mod machine;
mod ternary;
#[cfg(test)]
mod tests;
mod weights;

use lambda_reduce::Fuel;
use lambda_term::{Index, TermId, TermStore};

pub use self::form::{FormedMatrix, ProductForm, WeightTooWide};
pub use self::generate::definitions;
pub use self::weights::WeightRow;
use crate::components::{Checked, ComponentGroup, GroupSource, Listed, Naming, bind_definitions};
use crate::cost::law::Law;
use crate::encoding::accumulator::write_digits;
use crate::encoding::lookup::maximum_weight;
use crate::library::{Library, LoadError};
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, ternary, unary};
use crate::reference::{
    CheckOptions, Checkable, Disagreement, ReferenceOverflow, Sampled, Specified, Supply,
    check_supplied,
};
use crate::typed::number::{Binary, Church};
use crate::typed::{
    Accumulator, Boolean, DigitVector, FormedRows, Function, Function2, Function3, List, LookupRow,
    LookupVector, MultiplierVector, Pair, Prepared, PreparedVector, Signed, TabledVector, TermType,
    TernaryRow, TernaryVector, Typed,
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
    prepared_vector: TermId,
    weight: TermId,
    row: TermId,
    rows: TermId,
    plain_vector: TermId,
    plain_row: TermId,
    plain_rows: TermId,
    multiplier: TermId,
    dot: TermId,
    multiplier_vector: TermId,
    multiplier_row: TermId,
    multiplier_rows: TermId,
    drop_digits: TermId,
    top: TermId,
    tabled_vector: TermId,
    tabled_row: TermId,
    tabled_rows: TermId,
    digit_vector: TermId,
    digit_row: TermId,
    digit_rows: TermId,
    lookup_vector: TermId,
    lookup_row: TermId,
    lookup_rows: TermId,
    lookup_wide_row: TermId,
    lookup_wide_rows: TermId,
    ternary_row: TermId,
    ternary_four_vector: TermId,
    ternary_four_rows: TermId,
    ternary_five_vector: TermId,
    ternary_five_rows: TermId,
    apply: TermId,
}

/// The type of [`Accumulators::rows`] and of every [form](ProductForm) of
/// the product: a matrix of integers, then a vector, to the vector of their
/// products.
pub type Rows = Function2<List<List<Signed>>, List<Signed>, List<Signed>>;

/// The type of the preparation of a vector for the rows of one
/// [form](ProductForm) of the product, `V` its prepared vector.
pub type Preparation<V> = Function<List<Signed>, V>;

/// The type of a row of one [form](ProductForm) of the product: the row,
/// then a vector prepared as `V`, to their dot product.
pub type Row<V> = Function2<List<Signed>, V, Signed>;

/// The type of [`Accumulators::top`]: a count of bits, then an
/// accumulator, to its top bits, the count of the bits below them, and
/// whether any of those is not zero.
pub type Top = Function2<Church, Accumulator, Pair<Binary, Pair<Binary, Boolean>>>;

/// The product of a matrix with a vector, row by row; a row longer than the
/// vector meets zeros, and one shorter ignores the rest of the vector.
fn product(matrix: &[Vec<Integer>], vector: &[Integer]) -> Vec<Integer> {
    matrix.iter().map(|row| dot_product(row, vector)).collect()
}

/// The dot product of two vectors, as long as the shorter.
fn dot_product(row: &[Integer], vector: &[Integer]) -> Integer {
    row.iter().zip(vector).map(|(w, x)| w * x).sum()
}

/// The whole product of a form, `term`.
fn whole(term: TermId) -> Specified<Rows> {
    Specified::new(
        Typed::assume(term),
        binary(|matrix: Vec<Vec<Integer>>, vector: Vec<Integer>| product(&matrix, &vector)),
    )
}

/// The preparation of a vector of a form, `term`: what it prepares is the
/// vector, for the row of the same form.
fn preparation<V: TermType<Value = Vec<Integer>>>(term: TermId) -> Specified<Preparation<V>> {
    Specified::new(Typed::assume(term), unary(|vector: Vec<Integer>| vector))
}

/// The row of a form, `term`, written as `R`, on a vector prepared for it.
fn row_on<R, V>(term: TermId) -> Specified<Function2<R, V, Signed>>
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

/// Checks the pieces of a form of the product: the row on vectors
/// prepared for it, and the preparation through the row, `λr v. row r
/// (prepare v)` on every pair of samples. The two counts of evaluations
/// come back in that order: the preparation's, then the row's.
fn check_form<R, V>(
    preparation: Specified<Preparation<V>>,
    row: Specified<Function2<R, V, Signed>>,
    library: &mut Library,
    fuel: Fuel,
    options: CheckOptions,
) -> (Result<usize, Disagreement>, Result<usize, Disagreement>)
where
    R: Sampled + TermType<Value = Vec<Integer>>,
    V: TermType<Value = Vec<Integer>>,
{
    let through = {
        let store = library.store_mut();
        let r = store.var(Index::new(1));
        let v = store.var(Index::ZERO);
        let prepared = store.app(preparation.term().term(), v);
        let applied = store.app(row.term().term(), r);
        let body = store.app(applied, prepared);
        let inner = store.abs(body);
        let term = store.abs(inner);
        let composed: Specified<Function2<R, List<Signed>, Signed>> = Specified::new(
            Typed::assume(term),
            binary(|row: Vec<Integer>, vector: Vec<Integer>| dot_product(&row, &vector)),
        );
        Checkable::check_with(&composed, library, fuel, options)
    };
    let supplied = move |library: &mut Library| -> Supply<(Specified<R>, Specified<V>)> {
        let store = library.store_mut();
        let rows = R::samples(store);
        let mut supplied = Vec::new();
        for vector in sample_vectors() {
            let prepared = preparation.apply_to(vector, store);
            for row in &rows {
                supplied.push((row.clone(), prepared.clone()));
            }
        }
        Ok(supplied)
    };
    let on_prepared = check_supplied(&row, supplied, library, fuel, options);
    (through, on_prepared)
}

/// The vectors the rows of every form are checked on, prepared: none,
/// shorter than most rows, and longer, with small, wide and negative
/// entries.
fn sample_vectors() -> Vec<Vec<Integer>> {
    let vector = |entries: &[i64]| entries.iter().map(|&x| Integer::from(x)).collect::<Vec<_>>();
    vec![
        vector(&[]),
        vector(&[3, -2, 0]),
        vector(&[1, 0, -1, 5, -7, 2, 0, 9]),
        vector(&[
            1000, -70_000, 65_537, 2, -3, 0, 4, 5, -6, 7, 8, -9, 10, 11, 12, -13, 14, 15, 16, 17,
            -18,
        ]),
    ]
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

/// The matrices the products are checked on: none, few rows, and many
/// rows with rows of every kind: zero, one weight, small weights, weights
/// of every level, negative ones, and a row that is longer than most
/// vectors.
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
    // Twelve bits and less, for the rows of lookups: every split of a
    // weight into two signed digits of six bits, the top ones included.
    let lookups = vec![
        row(&[4095, -4095, 4064, -4063, 2080, -2081, 64, -64]),
        row(&[31, -32, 32, 33, -33, 63, 0, 1]),
        row(&[4000, 0, -1, 2047, -2048, 100, 0, 7]),
    ];
    // Fourteen bits and the widest of eighteen, for the wide rows of
    // lookups: a third digit of every sign, alone and with the others.
    let wide = vec![
        row(&[8191, -8191, 4096, -4096, 2016, -2017, 133_120, -133_121]),
        row(&[262_143, -262_143, 0, 6000, -7000, 1, 4095, -64]),
    ];
    // Ternary weights, for the rows of ternary blocks: every pattern of a
    // block of two, rows that fill their last block of four or of five and
    // rows that leave it short, and a row longer than most vectors.
    let ternary = vec![
        row(&[1, -1, 0, 1, -1, -1, 0, 0, 1, 1]),
        row(&[0, 0, 0, 0, -1, 0, 1, 0]),
        row(&[-1, 1, 1, -1, 0]),
        row(&[1]),
        row(&[0, -1, 0, 1, 1, 0, -1, -1, 1, 0, 0, 1, -1, 1, 0, 1, -1, 0, 0, -1, 1]),
    ];
    vec![Vec::new(), few, many, lookups, wide, ternary]
}

impl<const K: usize> Sampled for TernaryRow<K> {
    /// The rows the products are checked on whose weights are all −1, 0
    /// or 1.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let held =
            |row: &Vec<Integer>| row.iter().all(|weight| weight.magnitude() <= Natural::one());
        sample_matrices()
            .into_iter()
            .flatten()
            .filter(held)
            .map(|row| Specified::value(row, store))
            .collect()
    }
}

impl<const D: usize, const N: usize> Sampled for LookupRow<D, N> {
    /// The rows the products are checked on whose weights the row holds,
    /// and a row of the widest weights it holds, of both signs.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let maximum = Integer::from(maximum_weight::<D, N>());
        let held =
            |row: &Vec<Integer>| row.iter().all(|weight| weight.magnitude() <= maximum.magnitude());
        let widest =
            vec![maximum.clone(), -&maximum, Integer::from(1), -&maximum + Integer::from(1)];
        sample_matrices()
            .into_iter()
            .flatten()
            .filter(held)
            .chain([widest])
            .map(|row| Specified::value(row, store))
            .collect()
    }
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
            prepared_vector,
            weight,
            row,
            rows,
            plain_vector,
            plain_row,
            plain_rows,
            multiplier,
            dot,
            multiplier_vector,
            multiplier_row,
            multiplier_rows,
            drop_digits,
            top,
            tabled_vector,
            tabled_row,
            tabled_rows,
            digit_vector,
            digit_row,
            digit_rows,
            lookup_vector,
            lookup_row,
            lookup_rows,
            lookup_wide_row,
            lookup_wide_rows,
            ternary_row,
            ternary_four_vector,
            ternary_four_rows,
            ternary_five_vector,
            ternary_five_rows,
            apply,
        ] = bind_definitions(library, &Self::definitions(), Self::NAMES)?;
        Ok(Self {
            zero,
            add,
            subtract,
            value,
            prepare,
            add_prepared,
            subtract_prepared,
            prepared_vector,
            weight,
            row,
            rows,
            plain_vector,
            plain_row,
            plain_rows,
            multiplier,
            dot,
            multiplier_vector,
            multiplier_row,
            multiplier_rows,
            drop_digits,
            top,
            tabled_vector,
            tabled_row,
            tabled_rows,
            digit_vector,
            digit_row,
            digit_rows,
            lookup_vector,
            lookup_row,
            lookup_rows,
            lookup_wide_row,
            lookup_wide_rows,
            ternary_row,
            ternary_four_vector,
            ternary_four_rows,
            ternary_five_vector,
            ternary_five_rows,
            apply,
        })
    }

    fn listing(&self) -> Vec<Listed> {
        let listed =
            |name: &'static str, signature, term| Listed { name: name.into(), signature, term };
        let [vector, row, rows] = [
            Preparation::<PreparedVector>::signature(),
            Row::<PreparedVector>::signature(),
            Rows::signature(),
        ];
        let accumulate = <Function2<Prepared, Accumulator, Accumulator>>::signature();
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
            listed(Self::NAMES[5], accumulate.clone(), self.add_prepared),
            listed(Self::NAMES[6], accumulate, self.subtract_prepared),
            listed(Self::NAMES[7], vector, self.prepared_vector),
            listed(
                Self::NAMES[8],
                <Function3<Signed, Prepared, Accumulator, Accumulator>>::signature(),
                self.weight,
            ),
            listed(Self::NAMES[9], row, self.row),
            listed(Self::NAMES[10], rows.clone(), self.rows),
            listed(Self::NAMES[11], Preparation::<List<Signed>>::signature(), self.plain_vector),
            listed(Self::NAMES[12], Row::<List<Signed>>::signature(), self.plain_row),
            listed(Self::NAMES[13], rows.clone(), self.plain_rows),
            listed(
                Self::NAMES[14],
                <Function3<Signed, Signed, Accumulator, Accumulator>>::signature(),
                self.multiplier,
            ),
            listed(
                Self::NAMES[15],
                <Function2<List<Signed>, List<Signed>, Signed>>::signature(),
                self.dot,
            ),
            listed(
                Self::NAMES[16],
                Preparation::<MultiplierVector>::signature(),
                self.multiplier_vector,
            ),
            listed(Self::NAMES[17], Row::<MultiplierVector>::signature(), self.multiplier_row),
            listed(Self::NAMES[18], rows.clone(), self.multiplier_rows),
            listed(
                Self::NAMES[19],
                <Function2<Church, Accumulator, Pair<Signed, Boolean>>>::signature(),
                self.drop_digits,
            ),
            listed(Self::NAMES[20], <Top>::signature(), self.top),
            listed(Self::NAMES[21], Preparation::<TabledVector>::signature(), self.tabled_vector),
            listed(Self::NAMES[22], Row::<TabledVector>::signature(), self.tabled_row),
            listed(Self::NAMES[23], rows.clone(), self.tabled_rows),
            listed(Self::NAMES[24], Preparation::<DigitVector>::signature(), self.digit_vector),
            listed(Self::NAMES[25], Row::<DigitVector>::signature(), self.digit_row),
            listed(Self::NAMES[26], rows, self.digit_rows),
            listed(
                Self::NAMES[27],
                Preparation::<LookupVector<3>>::signature(),
                self.lookup_vector,
            ),
            listed(
                Self::NAMES[28],
                <Function2<LookupRow<3, 2>, LookupVector<3>, Signed>>::signature(),
                self.lookup_row,
            ),
            listed(
                Self::NAMES[29],
                <Function2<List<LookupRow<3, 2>>, List<Signed>, List<Signed>>>::signature(),
                self.lookup_rows,
            ),
            listed(
                Self::NAMES[30],
                <Function2<LookupRow<3, 3>, LookupVector<3>, Signed>>::signature(),
                self.lookup_wide_row,
            ),
            listed(
                Self::NAMES[31],
                <Function2<List<LookupRow<3, 3>>, List<Signed>, List<Signed>>>::signature(),
                self.lookup_wide_rows,
            ),
            listed(
                Self::NAMES[32],
                <Function2<TernaryRow<4>, TernaryVector<4>, Signed>>::signature(),
                self.ternary_row,
            ),
            listed(
                Self::NAMES[33],
                Preparation::<TernaryVector<4>>::signature(),
                self.ternary_four_vector,
            ),
            listed(
                Self::NAMES[34],
                <Function2<List<TernaryRow<4>>, List<Signed>, List<Signed>>>::signature(),
                self.ternary_four_rows,
            ),
            listed(
                Self::NAMES[35],
                Preparation::<TernaryVector<5>>::signature(),
                self.ternary_five_vector,
            ),
            listed(
                Self::NAMES[36],
                <Function2<List<TernaryRow<5>>, List<Signed>, List<Signed>>>::signature(),
                self.ternary_five_rows,
            ),
            listed(
                Self::NAMES[37],
                <Function2<FormedRows, List<Signed>, List<Signed>>>::signature(),
                self.apply,
            ),
        ]
    }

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
        let (through, on_prepared) =
            check_form(self.prepared_vector(), self.row(), library, fuel, options);
        record(Self::NAMES[7], through)?;
        record(Self::NAMES[8], check_supplied(&self.weight(), weighed, library, fuel, options))?;
        record(Self::NAMES[9], on_prepared)?;
        let matrices = |library: &mut Library| -> Supply<(Specified<List<List<Signed>>>,)> {
            let store = library.store_mut();
            Ok(sample_matrices().into_iter().map(|m| (Specified::value(m, store),)).collect())
        };
        record(Self::NAMES[10], check_supplied(&self.rows(), matrices, library, fuel, options))?;
        let (through, on_prepared) =
            check_form(self.plain_vector(), self.plain_row(), library, fuel, options);
        record(Self::NAMES[11], through)?;
        record(Self::NAMES[12], on_prepared)?;
        record(
            Self::NAMES[13],
            check_supplied(&self.plain_rows(), matrices, library, fuel, options),
        )?;
        record(Self::NAMES[14], Checkable::check_with(&self.multiplier(), library, fuel, options))?;
        record(Self::NAMES[15], Checkable::check_with(&self.dot(), library, fuel, options))?;
        let (through, on_prepared) =
            check_form(self.multiplier_vector(), self.multiplier_row(), library, fuel, options);
        record(Self::NAMES[16], through)?;
        record(Self::NAMES[17], on_prepared)?;
        record(
            Self::NAMES[18],
            check_supplied(&self.multiplier_rows(), matrices, library, fuel, options),
        )?;
        record(
            Self::NAMES[19],
            Checkable::check_with(&self.drop_digits(), library, fuel, options),
        )?;
        record(Self::NAMES[20], Checkable::check_with(&self.top(), library, fuel, options))?;
        let (through, on_prepared) =
            check_form(self.tabled_vector(), self.tabled_row(), library, fuel, options);
        record(Self::NAMES[21], through)?;
        record(Self::NAMES[22], on_prepared)?;
        record(
            Self::NAMES[23],
            Checkable::check_with(&self.tabled_rows(), library, fuel, options),
        )?;
        let (through, on_prepared) =
            check_form(self.digit_vector(), self.digit_row(), library, fuel, options);
        record(Self::NAMES[24], through)?;
        record(Self::NAMES[25], on_prepared)?;
        record(Self::NAMES[26], Checkable::check_with(&self.digit_rows(), library, fuel, options))?;
        let formed = |library: &mut Library| -> Supply<(Specified<FormedRows>,)> {
            let mut supplied = Vec::new();
            for form in ProductForm::ALL {
                for rows in sample_matrices() {
                    if let Ok(matrix) = FormedMatrix::new(form, rows) {
                        supplied.push((Specified::new(matrix.term(library), matrix),));
                    }
                }
            }
            Ok(supplied)
        };
        let (through, on_prepared) =
            check_form(self.lookup_vector(), self.lookup_row(), library, fuel, options);
        record(Self::NAMES[27], through)?;
        record(Self::NAMES[28], on_prepared)?;
        record(
            Self::NAMES[29],
            Checkable::check_with(&self.lookup_rows(), library, fuel, options),
        )?;
        let (_, on_prepared) =
            check_form(self.lookup_vector(), self.lookup_wide_row(), library, fuel, options);
        record(Self::NAMES[30], on_prepared)?;
        record(
            Self::NAMES[31],
            Checkable::check_with(&self.lookup_wide_rows(), library, fuel, options),
        )?;
        let (four_through, four_on_prepared) =
            check_form(self.ternary_vector::<4>(), self.ternary_row::<4>(), library, fuel, options);
        let (five_through, five_on_prepared) =
            check_form(self.ternary_vector::<5>(), self.ternary_row::<5>(), library, fuel, options);
        record(
            Self::NAMES[32],
            four_on_prepared.and_then(|four| five_on_prepared.map(|five| four + five)),
        )?;
        record(Self::NAMES[33], four_through)?;
        record(
            Self::NAMES[34],
            Checkable::check_with(&self.ternary_rows::<4>(), library, fuel, options),
        )?;
        record(Self::NAMES[35], five_through)?;
        record(
            Self::NAMES[36],
            Checkable::check_with(&self.ternary_rows::<5>(), library, fuel, options),
        )?;
        record(Self::NAMES[37], check_supplied(&self.apply(), formed, library, fuel, options))?;
        Ok(checked)
    }

    fn laws(&self) -> Vec<Law> {
        laws::laws(self).into_iter().map(Law::from).collect()
    }
}
