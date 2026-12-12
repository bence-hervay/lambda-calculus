//! Unary numerals as data: zero, or the successor of a number.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep};
use super::scott::Constructors;
use crate::typed::{TermType, Typed, Unary};

/// Zero has no fields; a successor has one, the number before it.
const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0, 1]);

const ZERO: u32 = 0;
const SUCCESSOR: u32 = 1;

/// Zero is `λz s. z` and the successor of `n` is `λz s. s n`: two is
/// `λz s. s (λz s. s (λz s. z))`. The term has a constructor for every
/// unit, so encoding and decoding take time and store space proportional
/// to the number.
impl Encoding for Unary {
    fn encode(value: &u64, store: &mut TermStore) -> Typed<Self> {
        let mut number = CONSTRUCTORS.construct(ZERO, &[], store);
        for _ in 0..*value {
            number = CONSTRUCTORS.construct(SUCCESSOR, &[number], store);
        }
        Typed::assume(number)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<u64, DecodeError> {
        let mut fields = Vec::new();
        let mut rest = term;
        let mut value = 0_u64;
        loop {
            let alternative = CONSTRUCTORS.inspect(store, rest, &mut fields).map_err(|found| {
                let error = DecodeError::new(Self::signature(), found, rest);
                if value == 0 { error } else { error.within(DecodeStep::Units(value)) }
            })?;
            match (alternative, &fields[..]) {
                (ZERO, []) => return Ok(value),
                (SUCCESSOR, &[predecessor]) => {
                    value += 1;
                    rest = predecessor;
                }
                _ => unreachable!("inspection checked the constructor against its field count"),
            }
        }
    }
}
