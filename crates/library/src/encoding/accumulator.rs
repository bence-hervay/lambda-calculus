//! Accumulators: integers in two's complement, in base four.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep};
use super::scott::Constructors;
use crate::number::{Integer, Natural};
use crate::typed::{Accumulator, Boolean, TermType, Typed};

/// The end has one field, the sign; each of the four digits has one, the
/// rest.
const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[1, 1, 1, 1, 1]);

/// The alternative of the end; the digit `d` is the alternative `d + 1`.
const END: u32 = 0;

/// The digits of `value`, least significant first, and whether its end is
/// negative: the fewest digits that write it. A negative value has the
/// digits of `−value − 1` subtracted from three.
#[must_use]
pub(crate) fn digits(value: &Integer) -> (Vec<u8>, bool) {
    let negative = value.is_negative();
    let magnitude = value.magnitude();
    let written = if negative {
        magnitude
            .checked_subtract(&Natural::from(1_u64))
            .expect("a negative integer is at least one away from zero")
    } else {
        magnitude
    };
    let bits: Vec<bool> = written.bits().collect();
    let digits = bits
        .chunks(2)
        .map(|pair| {
            let digit = u8::from(pair[0]) + 2 * u8::from(pair.get(1).copied().unwrap_or(false));
            if negative { 3 - digit } else { digit }
        })
        .collect();
    (digits, negative)
}

/// The accumulator with these digits, least significant first, in front of
/// the end of this sign: any digits at all, so that a test can write an
/// integer with more digits than it needs.
#[must_use]
pub(crate) fn write_digits(digits: &[u8], negative: bool, store: &mut TermStore) -> TermId {
    let sign = Boolean::encode(&negative, store).term();
    let mut term = CONSTRUCTORS.construct(END, &[sign], store);
    for &digit in digits.iter().rev() {
        assert!(digit < 4, "a digit in base four is below four");
        term = CONSTRUCTORS.construct(1 + u32::from(digit), &[term], store);
    }
    term
}

/// An integer is written with the fewest digits; reading accepts any
/// number of them.
impl Encoding for Accumulator {
    fn encode(value: &Integer, store: &mut TermStore) -> Typed<Self> {
        let (digits, negative) = digits(value);
        Typed::assume(write_digits(&digits, negative, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Integer, DecodeError> {
        let mut fields = Vec::new();
        let mut bits = Vec::new();
        let mut at = term;
        let negative = loop {
            let alternative = CONSTRUCTORS
                .inspect(store, at, &mut fields)
                .map_err(|found| DecodeError::new(Self::signature(), found, at))?;
            if alternative == END {
                let step = DecodeStep::Field { constructor: "end", position: 0 };
                break Boolean::decode(store, fields[0]).map_err(|error| error.within(step))?;
            }
            let digit = alternative - 1;
            bits.extend([digit & 1 == 1, digit & 2 == 2]);
            at = fields[0];
        };
        let written = Integer::from(Natural::from_bits(bits.iter().copied()));
        Ok(if negative {
            written - Integer::from(Natural::from(1_u64) << bits.len() as u64)
        } else {
            written
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::Found;

    #[test]
    fn every_integer_is_written_with_the_fewest_digits_and_read_back() {
        let mut store = TermStore::new();
        for value in -70_i64..=70 {
            let value = Integer::from(value);
            let (digits, negative) = digits(&value);
            let top = digits.last().copied();
            match (negative, top) {
                (false, Some(top)) => assert_ne!(top, 0, "{value:?} has a zero on top"),
                (true, Some(top)) => assert_ne!(top, 3, "{value:?} has a three on top"),
                (_, None) => assert!(value.is_zero() || value == -1),
            }
            let term = Accumulator::encode(&value, &mut store).term();
            assert_eq!(Accumulator::decode(&store, term), Ok(value));
        }
    }

    #[test]
    fn digits_beyond_the_fewest_change_nothing() {
        let mut store = TermStore::new();
        let zero = write_digits(&[0, 0, 0], false, &mut store);
        let minus_one = write_digits(&[3, 3], true, &mut store);
        let minus_five = write_digits(&[3, 2, 3, 3], true, &mut store);
        let sixty_four = write_digits(&[0, 0, 0, 1, 0], false, &mut store);
        assert_eq!(Accumulator::decode(&store, zero), Ok(Integer::zero()));
        assert_eq!(Accumulator::decode(&store, minus_one), Ok(Integer::from(-1)));
        assert_eq!(Accumulator::decode(&store, minus_five), Ok(Integer::from(-5)));
        assert_eq!(Accumulator::decode(&store, sixty_four), Ok(Integer::from(64)));
    }

    #[test]
    fn a_term_that_is_no_accumulator_is_refused_where_it_goes_wrong() {
        let mut store = TermStore::new();
        // A digit whose rest is a numeral of another kind.
        let church_zero = {
            let x = store.var(lambda_term::Index::ZERO);
            let inner = store.abs(x);
            store.abs(inner)
        };
        let digit = CONSTRUCTORS.construct(2, &[church_zero], &mut store);
        let error = Accumulator::decode(&store, digit).unwrap_err();
        assert_eq!(error.term, church_zero);
        assert_eq!(error.found, Found::Binders { expected: 5, found: 2 });
        // An end whose sign is no truth value.
        let end = CONSTRUCTORS.construct(END, &[digit], &mut store);
        assert!(Accumulator::decode(&store, end).is_err());
    }
}
