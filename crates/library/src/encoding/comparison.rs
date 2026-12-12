//! Comparisons: one of three alternatives.

use std::cmp::Ordering;

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::DecodeError;
use super::scott::Constructors;
use crate::typed::{Comparison, TermType, Typed};

/// None of the three constructors has fields.
const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0, 0, 0]);

/// *Less* is `λl e g. l`, *equal* is `λl e g. e` and *greater* is `λl e g. g`.
impl Encoding for Comparison {
    fn encode(value: &Ordering, store: &mut TermStore) -> Typed<Self> {
        let alternative = match value {
            Ordering::Less => 0,
            Ordering::Equal => 1,
            Ordering::Greater => 2,
        };
        Typed::assume(CONSTRUCTORS.construct(alternative, &[], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Ordering, DecodeError> {
        let alternative = CONSTRUCTORS
            .inspect(store, term, &mut Vec::new())
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        Ok(match alternative {
            0 => Ordering::Less,
            1 => Ordering::Equal,
            _ => Ordering::Greater,
        })
    }
}
