//! Church booleans: a truth value chooses between two alternatives.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::DecodeError;
use super::scott::Constructors;
use crate::typed::{Boolean, TermType, Typed};

/// Neither constructor has fields.
const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0, 0]);

/// `true` is `λa b. a` and `false` is `λa b. b`.
impl Encoding for Boolean {
    fn encode(value: &bool, store: &mut TermStore) -> Typed<Self> {
        let alternative = if *value { 0 } else { 1 };
        Typed::assume(CONSTRUCTORS.construct(alternative, &[], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<bool, DecodeError> {
        let alternative = CONSTRUCTORS
            .inspect(store, term, &mut Vec::new())
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        Ok(alternative == 0)
    }
}
