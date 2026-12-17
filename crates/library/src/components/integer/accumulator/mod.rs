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
//! activation ([`LookupRow`](crate::typed::LookupRow)). A weight is two
//! additions of entries, one into an accumulator of units and one into
//! one of sixty-fours; a row is a node a weight past the weights it shares
//! with every other row, a third of what a list of integers is.
//! [`lookup_wide_rows`](Accumulators::lookup_wide_rows) reads weights past
//! twelve bits on the same tables, as three signed digits of six: a third
//! addition of an entry where the third digit is not zero, into an
//! accumulator of its own.
//!
//! [`ternary_rows`](Accumulators::ternary_rows) does the same for weights
//! −1, 0 and 1, by blocks: every block of four activations (or five) keeps
//! a table of its sums with the signs of a pattern, and a row is written
//! natively, every block of weights as the path of its pattern into the
//! table of its block of activations
//! ([`TernaryRow`](crate::typed::TernaryRow)). A block of weights is one
//! addition of an entry, and a row a node a block past the blocks it
//! shares with every other row.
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

mod checks;
mod components;
mod digits;
mod form;
mod generate;
mod group;
mod laws;
mod lookup;
mod machine;
mod ternary;
#[cfg(test)]
mod tests;
mod weights;

use lambda_term::TermId;

pub use self::form::{FormedMatrix, ProductForm, WeightTooWide};
pub use self::generate::definitions;
pub use self::weights::WeightRow;
use crate::typed::number::{Binary, Church};
use crate::typed::{Accumulator, Boolean, Function, Function2, List, Pair, Signed};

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
