//! Numbers: unary, binary, decimal, signed and fixed-point, the bits and
//! digits they are made of, and the accumulators that add up integers.
//!
//! | marker          | value                                  | term                                        |
//! |-----------------|----------------------------------------|---------------------------------------------|
//! | [`Church`]      | `u64`                                  | `λf x. f (f (… x))`                         |
//! | [`Unary`]       | `u64`                                  | `λz s. s (λz s. s (… (λz s. z)))`           |
//! | [`Binary`]      | [`Natural`], a number of any size      | the bits, least significant first           |
//! | [`Bits`]        | `Vec<bool>`, least significant first   | the same, with any bits whatsoever          |
//! | [`Word<N>`]     | [`Natural`] below 2ᴺ                   | exactly `N` bits, zeros on top included     |
//! | [`Signed`]      | [`Integer`], a whole number of any size | zero, or a sign and a [`Binary`] magnitude |
//! | [`Fixed<S>`]    | [`Integer`] i, standing for i / 2ˢ      | the [`Signed`] integer i                   |
//! | [`Accumulator`] | [`Integer`]                            | base-four digits, two's complement          |
//! | [`Prepared`]    | [`Integer`]                            | functions that add it and take it away      |
//! | [`PreparedVector`], [`TabledVector`], [`DigitVector`], [`MultiplierVector`] | `Vec<Integer>` | a vector made ready for the rows of one form of product |
//! | [`LookupRow<D, N>`] | `Vec<Integer>`                     | every weight as the paths of its `N` digits into its activation's table |
//! | [`LookupVector<D>`] | `Vec<Integer>`                     | every activation with a table of its multiples below 4ᴰ |
//! | [`TernaryRow<K>`] | `Vec<Integer>`                       | every block of `K` ternary weights as the path of its pattern into its table |
//! | [`TernaryVector<K>`] | `Vec<Integer>`                    | every block of `K` activations with a table of its sums with signs |
//! | [`FormedWeight`] | [`Integer`]                           | a weight in a form's own encoding            |
//! | [`FormedRow`]   | `Vec<Integer>`                         | the weights in a form's own encoding         |
//! | [`MadeRow`]     | `Vec<Integer>`                         | a form's row applied to a [`FormedRow`]      |
//! | [`FormedRows`]  | [`FormedMatrix`]                       | the pair of a form's preparation and its rows |
//! | [`Digit`]       | `u8` from 0 to 9                       | one of ten constructors, `λd0 … d9. di`     |
//! | [`Decimal`]     | [`Natural`]                            | its digits, most significant first          |
//!
//! A [`Binary`] numeral is canonical: its most significant bit is a one,
//! so that every number has exactly one numeral and equal numbers are equal
//! terms. [`Bits`] is what remains without that promise. Arithmetic passes
//! through such strings on its way (the difference of two numbers has zero
//! bits in front until they are removed), and a component that produces one
//! says so in its type. [`Binary`] is [`Represented`] by [`Bits`]: every
//! numeral is a string of bits, and a string of bits is a numeral where
//! somebody vouches for it.
//!
//! The other markers are readings of these terms with a promise more.
//! A [`Word<N>`] is a string of [`Bits`] of exactly `N` bits, the zeros
//! above the number's top bit included: what a machine word is, and what
//! arithmetic modulo 2ᴺ works on. A [`Fixed<S>`] number is a [`Signed`]
//! integer with `S` binary digits after the point; every component for
//! integers works on it, and only those that move the point (multiplying,
//! dividing) need to know `S`. A [`Decimal`] is a list of [`Digit`]s with
//! the promise of a [`Binary`] numeral: no zero in front.

use super::marker::{Represented, TermType};
use super::signature::{Signature, SignatureArgument};
use crate::components::integer::accumulator::FormedMatrix;
use crate::number::{Integer, Natural};

/// A natural number in unary, as a Church numeral: `λf x. f (f (… x))` with
/// one `f` for every unit.
///
/// The native value is a `u64`: a numeral that does not fit one would not
/// fit any memory either.
pub struct Church(());

/// A natural number in unary, as data: `λz s. z` is zero and `λz s. s n`
/// the successor of `n`, a Scott numeral.
///
/// A [`Church`] numeral is its own loop and cannot be taken apart; a unary
/// numeral is taken apart in one step, so its predecessor is free and a
/// comparison stops at the smaller number. It is the unary number to keep
/// as data: an index, a small counter.
///
/// The native value is a `u64`, as for a Church numeral.
pub struct Unary(());

/// A natural number in binary: a list of bits, least significant first, built
/// from the three constructors `λe z o. e` (no more bits), `λe z o. z rest`
/// (a zero bit) and `λe z o. o rest` (a one bit), and ending after the most
/// significant one bit.
///
/// The native value is a [`Natural`]: the numeral has as many bits as the
/// number needs, and so has its value.
pub struct Binary(());

/// A string of bits, least significant first, built from the constructors
/// of a [`Binary`] numeral but free to end in zero bits.
///
/// As a number it is the number of its bits, whatever zeros follow, but two
/// strings for the same number are different terms and different values.
pub struct Bits(());

/// A word of `N` bits: a string of [`Bits`], least significant first, of
/// exactly `N` bits, with the zeros above the number's most significant one
/// bit written out. Zero of eight bits is eight zero bits.
///
/// The native value is the number the bits spell, a [`Natural`] below 2ᴺ:
/// the unsigned reading. A component that reads the word as a signed
/// number in two's complement says so in its reference.
pub struct Word<const N: usize>(());

/// An integer, in sign and magnitude: `λz p n. z` is zero, `λz p n. p m`
/// the positive number `m` and `λz p n. n m` the negative number `−m`,
/// where `m` is a [`Binary`] numeral other than zero.
///
/// Zero has a constructor of its own and a magnitude is never zero, so
/// every integer has exactly one term, and the sign is known without
/// looking at a single bit.
pub struct Signed(());

/// An integer in two's complement, in base four, least significant digit
/// first: `λe a b c d. a rest` is the digit zero in front of `rest`, `b`, `c`
/// and `d` the digits one to three, and `λe a b c d. e s` the end, which
/// stands for zeros for ever when the [`Boolean`](super::Boolean) `s` is
/// false and for threes for ever when it is true. Minus one is the end
/// alone, with `s` true.
///
/// It is what the [accumulator](crate::components::integer::accumulator)
/// adds up into: adding a number of either sign walks that number's digits
/// and stops where its carry does, whatever the length of the accumulator.
/// An integer has many terms (zeros above a positive one, threes above a
/// negative one, change nothing), and every one of them is read back.
///
/// The native value is the [`Integer`].
pub struct Accumulator(());

/// An integer prepared for adding into an [`Accumulator`]:
/// `λk. k add subtract more`, where `add` and `subtract` are functions from
/// accumulators to accumulators that add the integer and take it away,
/// digit by digit, and `more` holds the same for twice and three times the
/// integer, and the integer itself. It is made once and used for every
/// addition, so the work of taking the integer apart is not done again.
///
/// It has no canonical term and no encoding: a prepared integer is what
/// `accumulator_prepare` makes. The native value is the integer.
pub struct Prepared(());

/// A vector of integers prepared for [`accumulator_row`]: `λk. k cells v`,
/// where the cells hold every activation, `λc. c add subtract more rest`,
/// its [`Prepared`] fields side by side, and zeros for ever after the last,
/// and `v` is the vector as it is, for the rows that multiply integers.
///
/// Each form of the product of a matrix with a vector has a preparation of
/// its own and a row that runs on it, and the whole product is the rows
/// mapped over one preparation: this type and the three beside it keep a
/// row of one form from being run on another form's preparation. None has
/// a canonical term or an encoding. The native value is the vector.
///
/// [`accumulator_row`]: crate::components::integer::accumulator::Accumulators::row
pub struct PreparedVector(());

/// A vector of integers prepared for [`accumulator_tabled_row`]: every
/// activation with a table of its multiples by the magnitudes below 256.
/// The native value is the vector.
///
/// [`accumulator_tabled_row`]: crate::components::integer::accumulator::Accumulators::tabled_row
pub struct TabledVector(());

/// A vector of integers prepared for [`accumulator_digit_row`]: every
/// activation with a table of its multiples by the magnitudes 0 to 32,
/// once for adding and once for subtracting. The native value is the
/// vector.
///
/// [`accumulator_digit_row`]: crate::components::integer::accumulator::Accumulators::digit_row
pub struct DigitVector(());

/// A vector of integers prepared for [`accumulator_multiplier_row`]: every
/// activation made a multiplier, which reads the weight it meets by its
/// digits. The native value is the vector.
///
/// [`accumulator_multiplier_row`]: crate::components::integer::accumulator::Accumulators::multiplier_row
pub struct MultiplierVector(());

/// A row of integer weights written for lookups into tables of depth `D`:
/// every weight as `N` signed digits of `2·D` bits, each the path of its
/// magnitude into the table of its activation, `D` choices of four, with
/// the field that adds the entry or takes it away. The row is
/// `λs. s w1 … wn end`, a weight `λT a0 … a(N−1) k. k e0 … e(N−1)` whose
/// `ei` is `T c1 … cD f ai`, or `ai` for a digit zero, and the end
/// `λT a0 … a(N−1) k f. f a0 … a(N−1)`: it is written natively, and the
/// row that reads it compiles nothing. The native value is the weights,
/// each of magnitude at most 4^(D·N) − 1.
///
/// `D` and `N` are at least one, and `D · N` at most 31.
pub struct LookupRow<const D: usize, const N: usize>(());

/// A vector of integers prepared for lookups: every activation with a
/// table of its multiples by the magnitudes below 4ᴰ, `D` choices of four
/// deep, each entry built the first time a row asks for it. The native
/// value is the vector.
pub struct LookupVector<const D: usize>(());

/// A row of ternary weights written for blocks of `K`: every block of `K`
/// weights, the last padded with zeros, as the path of its pattern into
/// the table of its block of activations, made canonical so that its first
/// weight that is not zero is 1, and the field that gives the sign back.
/// The row is `λs. s b1 … bm end`; a block is `λT acc k. k (T c1 … cK f
/// acc)`, every `ci` the choice `λc0 c1 c2. cj` of the weight −1, 0 or 1,
/// `f` the field `λa s. a` that adds the entry or `λa s. s` that takes it
/// away, and a block of zeros `λT acc k. k acc`; the end is
/// `λT acc k f. f acc r`, which hands the accumulator to the finish with
/// the Church numeral `r` of the zeros the last block is padded with. A
/// block that occurs again in a row is the same term. The native value is
/// the weights, each −1, 0 or 1.
pub struct TernaryRow<const K: usize>(());

/// A vector of integers prepared for rows of ternary blocks of `K`: every
/// block of `K` activations, the last padded with zeros, with a table of
/// its 3ᴷ sums with the signs of a pattern, `K` choices of three deep, each
/// entry built the first time a row asks for it. The native value is the
/// vector.
pub struct TernaryVector<const K: usize>(());

/// An integer weight in the own encoding of a form of product: what a row
/// in that encoding is built over, written natively by
/// [`ProductForm::encode_weight`]. For the forms that compile their rows,
/// it is the [`Signed`] integer; for a form of lookups, the paths of its
/// digits; for a form of ternary blocks, its choice of a level of a table.
/// The native value is the weight.
///
/// [`ProductForm::encode_weight`]: crate::ProductForm::encode_weight
pub struct FormedWeight(());

/// A row of integer weights in the own encoding of a form of product: what
/// the form's row takes, written natively by
/// [`ProductForm::encode_row`]. For the forms that compile their rows, it
/// is the [`List`](super::List) of the weights. The native value is the
/// weights.
///
/// [`ProductForm::encode_row`]: crate::ProductForm::encode_row
pub struct FormedRow(());

/// A row made by the row of a form of product: the form's row applied to a
/// [`FormedRow`], a redex that makes the row when it is first reduced, and
/// a function of a vector prepared for that form to the row's dot product
/// with it. The native value is the weights.
///
/// [`ProductForm::make_row`] writes one.
///
/// [`ProductForm::make_row`]: crate::ProductForm::make_row
pub struct MadeRow(());

/// A matrix of integer weights held in a form of product: the [`Pair`] of
/// the form's preparation of a vector and the [`List`](super::List) of its
/// rows, each a [`MadeRow`]. The native value is the [`FormedMatrix`], the form and the
/// rows; [`FormedMatrix::term`] writes it, and
/// [`apply`](crate::Accumulators::apply) multiplies it with a vector
/// whatever its form.
///
/// [`Pair`]: super::Pair
pub struct FormedRows(());

/// A number with `S` binary digits after the point: the [`Signed`]
/// integer `i` stands for `i / 2ˢ`.
///
/// The native value is that integer `i`, so that a reference computes
/// exactly what the term computes, rounding included. The term is the
/// integer's own ([`Represented`]): adding, subtracting, negating and
/// comparing fixed-point numbers is doing so to integers.
pub struct Fixed<const S: usize>(());

/// A decimal digit: one of ten constructors without fields, `λd0 d1 … d9.
/// di` for the digit `i`. Taking it apart is one application, whichever
/// digit it is.
///
/// The native value is a `u8` below ten.
pub struct Digit(());

/// A natural number in decimal: a [`List`](super::List) of [`Digit`]s, most
/// significant first, as it is read and written. Zero is the one digit 0;
/// every other number starts with a digit other than 0, so that every
/// number has exactly one term, as with [`Binary`].
///
/// The native value is a [`Natural`].
pub struct Decimal(());

impl TermType for Church {
    type Value = u64;

    fn signature() -> Signature {
        Signature::named("Church")
    }
}

impl TermType for Unary {
    type Value = u64;

    fn signature() -> Signature {
        Signature::named("Unary")
    }
}

impl TermType for Binary {
    type Value = Natural;

    fn signature() -> Signature {
        Signature::named("Binary")
    }
}

impl TermType for Bits {
    type Value = Vec<bool>;

    fn signature() -> Signature {
        Signature::named("Bits")
    }
}

/// A numeral is the string of its bits.
impl Represented for Binary {
    type Representation = Bits;

    fn represent(value: Natural) -> Vec<bool> {
        value.bits().collect()
    }
}

impl<const N: usize> TermType for Word<N> {
    type Value = Natural;

    fn signature() -> Signature {
        Signature::data("Word", [SignatureArgument::Size(N as u64)])
    }
}

impl TermType for Signed {
    type Value = Integer;

    fn signature() -> Signature {
        Signature::named("Signed")
    }
}

impl TermType for Accumulator {
    type Value = Integer;

    fn signature() -> Signature {
        Signature::named("Accumulator")
    }
}

impl TermType for Prepared {
    type Value = Integer;

    fn signature() -> Signature {
        Signature::named("Prepared")
    }
}

impl TermType for PreparedVector {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("PreparedVector")
    }
}

impl TermType for TabledVector {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("TabledVector")
    }
}

impl TermType for DigitVector {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("DigitVector")
    }
}

impl TermType for FormedRow {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("FormedRow")
    }
}

impl<const D: usize, const N: usize> TermType for LookupRow<D, N> {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::data(
            "LookupRow",
            [SignatureArgument::Size(D as u64), SignatureArgument::Size(N as u64)],
        )
    }
}

impl<const D: usize> TermType for LookupVector<D> {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::data("LookupVector", [SignatureArgument::Size(D as u64)])
    }
}

impl<const K: usize> TermType for TernaryRow<K> {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::data("TernaryRow", [SignatureArgument::Size(K as u64)])
    }
}

impl<const K: usize> TermType for TernaryVector<K> {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::data("TernaryVector", [SignatureArgument::Size(K as u64)])
    }
}

impl TermType for FormedWeight {
    type Value = Integer;

    fn signature() -> Signature {
        Signature::named("FormedWeight")
    }
}

impl TermType for MadeRow {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("MadeRow")
    }
}

impl TermType for FormedRows {
    type Value = FormedMatrix;

    fn signature() -> Signature {
        Signature::named("FormedRows")
    }
}

impl TermType for MultiplierVector {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("MultiplierVector")
    }
}

impl<const S: usize> TermType for Fixed<S> {
    type Value = Integer;

    fn signature() -> Signature {
        Signature::data("Fixed", [SignatureArgument::Size(S as u64)])
    }
}

impl TermType for Digit {
    type Value = u8;

    fn signature() -> Signature {
        Signature::named("Digit")
    }
}

impl TermType for Decimal {
    type Value = Natural;

    fn signature() -> Signature {
        Signature::named("Decimal")
    }
}

/// A decimal number is the list of its digits.
impl Represented for Decimal {
    type Representation = super::List<Digit>;

    fn represent(value: Natural) -> Vec<u8> {
        decimal_digits(&value)
    }
}

/// The decimal digits of `value`, most significant first: `[0]` for zero.
pub(crate) fn decimal_digits(value: &Natural) -> Vec<u8> {
    value.to_string().bytes().map(|byte| byte - b'0').collect()
}

/// A word is the string of its `N` bits.
impl<const N: usize> Represented for Word<N> {
    type Representation = Bits;

    /// # Panics
    ///
    /// Panics if `value` is not below 2ᴺ, which no word holds.
    fn represent(value: Natural) -> Vec<bool> {
        word_bits::<N>(&value)
    }
}

/// A fixed-point number is the integer that counts its units of 2⁻ˢ.
impl<const S: usize> Represented for Fixed<S> {
    type Representation = Signed;

    fn represent(value: Integer) -> Integer {
        value
    }
}

/// The `N` bits of the word for `value`, least significant first.
///
/// # Panics
///
/// Panics if `value` is not below 2ᴺ: a caller that hands a word a larger
/// number has broken the contract of the type.
pub(crate) fn word_bits<const N: usize>(value: &Natural) -> Vec<bool> {
    assert!(
        value.bit_length() <= N as u64,
        "a word of {N} bit(s) holds the numbers below 2^{N}, and {value} is not one of them"
    );
    (0..N as u64).map(|position| value.bit(position)).collect()
}
