//! Binary numerals: a number is the list of its bits.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep, Found};
use super::scott::Constructors;
use crate::number::Natural;
use crate::typed::number::{Binary, Bits};
use crate::typed::{self, Signature, TermType, Typed};

/// The largest number of bits a numeral may have to be decoded with the
/// 64-bit view of the numerals ([`typed::Binary`]): the width of its native
/// value type.
pub const BINARY_BITS: u32 = u64::BITS;

/// The end of the bits has no fields; a zero bit and a one bit each have
/// one, the more significant bits.
pub(crate) const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0, 1, 1]);

pub(crate) const END: u32 = 0;
pub(crate) const ZERO_BIT: u32 = 1;
pub(crate) const ONE_BIT: u32 = 2;

/// A number is the list of its bits, least significant first, ending after
/// its most significant one bit: zero is `λe z o. e`, and six (110₂) is
/// `λe z o. z (λe z o. o (λe z o. o (λe z o. e)))`.
///
/// The term has a handful of nodes per bit, so its size is logarithmic in
/// the number, and a number of any size has a numeral. Decoding rejects a
/// numeral with a most significant zero bit ([`Found::LeadingZeroBit`]):
/// it denotes a number, but it is not *the* numeral of that number.
impl Encoding for Binary {
    fn encode(value: &Natural, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(write_bits(value.bits().rev(), store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Natural, DecodeError> {
        let read = read_bits(store, term, Self::signature, None)?;
        match read.bits.last() {
            Some(false) => Err(read.wrong(Self::signature(), Found::LeadingZeroBit)),
            Some(true) | None => Ok(Natural::from_bits(read.bits)),
        }
    }
}

/// Any string of bits is written with the constructors of the numerals,
/// least significant bit first: `[false, true, false]` is
/// `λe z o. z (λe z o. o (λe z o. z (λe z o. e)))`, the number two with a
/// zero bit in front. Every such term decodes, to exactly its bits.
impl Encoding for Bits {
    fn encode(value: &Vec<bool>, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(write_bits(value.iter().rev().copied(), store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<bool>, DecodeError> {
        read_bits(store, term, Self::signature, None).map(|read| read.bits)
    }
}

/// The numerals of [`Binary`], for numbers that fit 64 bits. Decoding
/// rejects, besides what [`Binary`] rejects, a numeral with more than
/// [`BINARY_BITS`] bits ([`Found::TooManyBits`]).
impl Encoding for typed::Binary {
    fn encode(value: &u64, store: &mut TermStore) -> Typed<Self> {
        let significant_bits = u64::BITS - value.leading_zeros();
        let bits = (0..significant_bits).rev().map(|position| value >> position & 1 == 1);
        Typed::assume(write_bits(bits, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<u64, DecodeError> {
        let read = read_bits(store, term, Self::signature, Some(BINARY_BITS))?;
        match read.bits.last() {
            Some(false) => Err(read.wrong(Self::signature(), Found::LeadingZeroBit)),
            Some(true) | None => Ok(read
                .bits
                .iter()
                .enumerate()
                .fold(0, |value, (position, &bit)| value | u64::from(bit) << position)),
        }
    }
}

/// The string of the given bits, which are listed from the most significant
/// one: the term is built from its end.
pub(super) fn write_bits(
    most_significant_first: impl Iterator<Item = bool>,
    store: &mut TermStore,
) -> TermId {
    let mut numeral = CONSTRUCTORS.construct(END, &[], store);
    for bit in most_significant_first {
        let constructor = if bit { ONE_BIT } else { ZERO_BIT };
        numeral = CONSTRUCTORS.construct(constructor, &[numeral], store);
    }
    numeral
}

/// A string of bits that was read to its end.
pub(super) struct ReadBits {
    /// The bits, least significant first.
    pub(super) bits: Vec<bool>,
    /// The term of the end.
    end: TermId,
}

impl ReadBits {
    /// An error about the end of the string.
    fn wrong(&self, expected: Signature, found: Found) -> DecodeError {
        blame(DecodeError::new(expected, found, self.end), self.bits.len())
    }
}

/// Says that `error` is about what is left after `bits` bits.
fn blame(error: DecodeError, bits: usize) -> DecodeError {
    if bits == 0 { error } else { error.within(DecodeStep::Bits(bits as u64)) }
}

/// Reads the bits of the string `term`, of which there may be at most
/// `limit`. `expected` is the type to name in an error.
pub(super) fn read_bits(
    store: &TermStore,
    term: TermId,
    expected: fn() -> Signature,
    limit: Option<u32>,
) -> Result<ReadBits, DecodeError> {
    let mut bits = Vec::new();
    let mut fields = Vec::new();
    let mut rest = term;
    loop {
        let wrong = |found| blame(DecodeError::new(expected(), found, rest), bits.len());
        let alternative = CONSTRUCTORS.inspect(store, rest, &mut fields).map_err(wrong)?;
        let (bit, more) = match (alternative, &fields[..]) {
            (END, []) => return Ok(ReadBits { bits, end: rest }),
            (ZERO_BIT, &[more]) => (false, more),
            (ONE_BIT, &[more]) => (true, more),
            _ => unreachable!("inspection checked the constructor against its field count"),
        };
        if let Some(limit) = limit
            && bits.len() == limit as usize
        {
            return Err(wrong(Found::TooManyBits { limit }));
        }
        bits.push(bit);
        rest = more;
    }
}
