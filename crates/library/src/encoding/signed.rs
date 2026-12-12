//! Integers in sign and magnitude, and the fixed-point numbers that are
//! written as integers.

use std::cmp::Ordering;

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep, Found};
use super::scott::Constructors;
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;
use crate::typed::{Fixed, Signature, Signed, TermType, Typed};

/// Zero has no fields; a positive and a negative number each have one, the
/// magnitude.
pub(crate) const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0, 1, 1]);

pub(crate) const ZERO: u32 = 0;
pub(crate) const POSITIVE: u32 = 1;
pub(crate) const NEGATIVE: u32 = 2;

/// Zero is `λz p n. z`, five is `λz p n. p five` and minus five
/// `λz p n. n five`, with the [`Binary`] numeral five. A positive or
/// negative number whose magnitude is zero is not an integer of this
/// encoding ([`Found::ZeroMagnitude`]): zero has its own constructor.
impl Encoding for Signed {
    fn encode(value: &Integer, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(write_signed(value, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Integer, DecodeError> {
        read_signed(store, term, Self::signature)
    }
}

/// A fixed-point number is written as the integer that counts its units:
/// with `S = 8`, 1.5 is the integer 384 and its term that of 384.
impl<const S: usize> Encoding for Fixed<S> {
    fn encode(value: &Integer, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(write_signed(value, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Integer, DecodeError> {
        read_signed(store, term, Self::signature)
    }
}

fn write_signed(value: &Integer, store: &mut TermStore) -> TermId {
    let alternative = match value.sign() {
        Ordering::Equal => return CONSTRUCTORS.construct(ZERO, &[], store),
        Ordering::Greater => POSITIVE,
        Ordering::Less => NEGATIVE,
    };
    let magnitude = Binary::encode(&value.magnitude(), store).term();
    CONSTRUCTORS.construct(alternative, &[magnitude], store)
}

/// Reads the integer `term`; `expected` is the type to name in an error.
fn read_signed(
    store: &TermStore,
    term: TermId,
    expected: fn() -> Signature,
) -> Result<Integer, DecodeError> {
    let mut fields = Vec::new();
    let alternative = CONSTRUCTORS
        .inspect(store, term, &mut fields)
        .map_err(|found| DecodeError::new(expected(), found, term))?;
    let negative = match (alternative, &fields[..]) {
        (ZERO, []) => return Ok(Integer::zero()),
        (POSITIVE, [_]) => false,
        (NEGATIVE, [_]) => true,
        _ => unreachable!("inspection checked the constructor against its field count"),
    };
    let magnitude: Natural =
        Binary::decode(store, fields[0]).map_err(|error| error.within(DecodeStep::Magnitude))?;
    if magnitude.is_zero() {
        return Err(DecodeError::new(expected(), Found::ZeroMagnitude, term));
    }
    Ok(Integer::from_sign_and_magnitude(negative, magnitude))
}
