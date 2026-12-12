//! Decimal digits, and the numbers written with them.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Found};
use super::list::{read_list, write_list};
use super::scott::Constructors;
use crate::number::Natural;
use crate::typed::number::decimal_digits;
use crate::typed::{Decimal, Digit, TermType, Typed};

/// Ten constructors, none with fields.
const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0; 10]);

/// The digit `i` is the `i`-th of ten constructors: 0 is
/// `λa b c d e f g h i j. a` and 9 is `λa b c d e f g h i j. j`.
///
/// # Panics
///
/// [`encode`](Encoding::encode) panics if the value is not below ten, which
/// no digit is.
impl Encoding for Digit {
    fn encode(value: &u8, store: &mut TermStore) -> Typed<Self> {
        assert!(*value < 10, "a decimal digit is below ten, and {value} is not");
        Typed::assume(CONSTRUCTORS.construct(u32::from(*value), &[], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<u8, DecodeError> {
        let alternative = CONSTRUCTORS
            .inspect(store, term, &mut Vec::new())
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        Ok(u8::try_from(alternative).expect("one of ten constructors"))
    }
}

/// A decimal number is the list of its digits, most significant first:
/// 205 is the list of the digits 2, 0 and 5, and zero the list of the one
/// digit 0. An empty list ([`Found::NoDigits`]) and a list that starts
/// with 0 and goes on ([`Found::LeadingZeroDigit`]) are not decimal numbers
/// of this encoding.
impl Encoding for Decimal {
    fn encode(value: &Natural, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(write_list::<Digit>(&decimal_digits(value), store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Natural, DecodeError> {
        let digits = read_list::<Digit>(store, term, Self::signature)?;
        let found = match digits.as_slice() {
            [] => Some(Found::NoDigits),
            [0, _, ..] => Some(Found::LeadingZeroDigit),
            _ => None,
        };
        if let Some(found) = found {
            return Err(DecodeError::new(Self::signature(), found, term));
        }
        Ok(digits.iter().fold(Natural::zero(), |number, &digit| {
            number * Natural::from(10) + Natural::from(u64::from(digit))
        }))
    }
}
