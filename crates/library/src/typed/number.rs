//! Numbers: unary, binary, signed and fixed-point, and the bits a binary
//! numeral is made of.
//!
//! | marker          | value                                  | term                                        |
//! |-----------------|----------------------------------------|---------------------------------------------|
//! | [`Church`]      | `u64`                                  | `λf x. f (f (… x))`                         |
//! | [`Binary`]      | [`Natural`], a number of any size      | the bits, least significant first           |
//! | [`Bits`]        | `Vec<bool>`, least significant first   | the same, with any bits whatsoever          |
//! | [`Word<N>`]     | [`Natural`] below 2ᴺ                   | exactly `N` bits, zeros on top included     |
//! | [`Signed`]      | [`Integer`], a whole number of any size | zero, or a sign and a [`Binary`] magnitude |
//! | [`Fixed<S>`]    | [`Integer`] i, standing for i / 2ˢ      | the [`Signed`] integer i                   |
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
//! dividing) need to know `S`.
//!
//! The marker [`Binary`](super::Binary) one level up is the 64-bit view of
//! the same terms that this crate had before its numbers lost their width.
//! It remains until its callers have moved here and then makes way for
//! this one.

use super::marker::{Represented, TermType};
use super::signature::{Signature, SignatureArgument};
use crate::number::{Integer, Natural};

/// A natural number in unary, as a Church numeral: `λf x. f (f (… x))` with
/// one `f` for every unit.
///
/// The native value is a `u64`: a numeral that does not fit one would not
/// fit any memory either.
pub struct Church(());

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

/// A number with `S` binary digits after the point: the [`Signed`]
/// integer `i` stands for `i / 2ˢ`.
///
/// The native value is that integer `i`, so that a reference computes
/// exactly what the term computes, rounding included. The term is the
/// integer's own ([`Represented`]): adding, subtracting, negating and
/// comparing fixed-point numbers is doing so to integers.
pub struct Fixed<const S: usize>(());

impl TermType for Church {
    type Value = u64;

    fn signature() -> Signature {
        Signature::named("Church")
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

impl<const S: usize> TermType for Fixed<S> {
    type Value = Integer;

    fn signature() -> Signature {
        Signature::data("Fixed", [SignatureArgument::Size(S as u64)])
    }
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
