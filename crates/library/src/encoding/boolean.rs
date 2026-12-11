//! Church booleans: a truth value chooses between two alternatives.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Shape};
use super::scott::{self, Constructed, Fields};
use crate::typed::{Boolean, Typed};

/// Neither constructor has fields.
const FIELD_COUNTS: [u32; 2] = [0, 0];

/// `true` is `λa b. a` and `false` is `λa b. b`.
impl Encoding for Boolean {
    fn encode(value: &bool, store: &mut TermStore) -> Typed<Self> {
        let alternative = if *value { 0 } else { 1 };
        Typed::assume(scott::construct(2, alternative, Fields::None, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<bool, DecodeError> {
        let Constructed { alternative, .. } = scott::inspect(store, term, &FIELD_COUNTS)
            .map_err(|found| DecodeError::new(Shape::Boolean, found, term))?;
        Ok(alternative == 0)
    }
}
