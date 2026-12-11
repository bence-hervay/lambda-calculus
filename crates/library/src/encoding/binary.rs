//! Binary numerals: a number is the list of its bits.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Found, Shape, Step};
use super::scott::{self, Constructed, Fields};
use crate::typed::{Binary, Typed};

/// The largest number of bits a binary numeral may have to be decoded: the
/// width of the native value type.
pub const BINARY_BITS: u32 = u64::BITS;

/// The end of the bits has no fields; a zero bit and a one bit each have
/// one, the more significant bits.
const FIELD_COUNTS: [u32; 3] = [0, 1, 1];

const END: u32 = 0;
const ZERO_BIT: u32 = 1;
const ONE_BIT: u32 = 2;

/// A number is the list of its bits, least significant first, ending after
/// its most significant one bit: zero is `λe z o. e`, and six (110₂) is
/// `λe z o. z (λe z o. o (λe z o. o (λe z o. e)))`.
///
/// The term has a handful of nodes per bit, so its size is logarithmic in
/// the number. Decoding rejects a numeral with a most significant zero bit
/// ([`Found::LeadingZeroBit`]) and one with more than [`BINARY_BITS`] bits
/// ([`Found::TooManyBits`]).
impl Encoding for Binary {
    fn encode(value: &u64, store: &mut TermStore) -> Typed<Self> {
        let mut numeral = scott::construct(3, END, Fields::None, store);
        let significant_bits = u64::BITS - value.leading_zeros();
        for position in (0..significant_bits).rev() {
            let bit = if value >> position & 1 == 1 { ONE_BIT } else { ZERO_BIT };
            numeral = scott::construct(3, bit, Fields::One(numeral), store);
        }
        Typed::assume(numeral)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<u64, DecodeError> {
        let mut value = 0_u64;
        let mut bits = 0_u32;
        let mut most_significant_is_one = true;
        let mut rest = term;
        loop {
            let wrong = |found| {
                let error = DecodeError::new(Shape::BinaryNumeral, found, rest);
                if bits == 0 { error } else { error.within(Step::Bits(bits)) }
            };
            let Constructed { alternative, fields } =
                scott::inspect(store, rest, &FIELD_COUNTS).map_err(wrong)?;
            let (bit, more) = match (alternative, fields) {
                (END, Fields::None) if most_significant_is_one => return Ok(value),
                (END, Fields::None) => return Err(wrong(Found::LeadingZeroBit)),
                (ZERO_BIT, Fields::One(more)) => (false, more),
                (ONE_BIT, Fields::One(more)) => (true, more),
                _ => unreachable!("inspection checked the constructor against its field count"),
            };
            if bits == BINARY_BITS {
                return Err(wrong(Found::TooManyBits { limit: BINARY_BITS }));
            }
            value |= u64::from(bit) << bits;
            bits += 1;
            most_significant_is_one = bit;
            rest = more;
        }
    }
}
