//! Comparisons: one of three alternatives.

use std::cmp::Ordering;

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Shape};
use super::scott::{self, Constructed, Fields};
use crate::typed::{Comparison, Typed};

/// None of the three constructors has fields.
const FIELD_COUNTS: [u32; 3] = [0, 0, 0];

/// *Less* is `λl e g. l`, *equal* is `λl e g. e` and *greater* is `λl e g. g`.
impl Encoding for Comparison {
    fn encode(value: &Ordering, store: &mut TermStore) -> Typed<Self> {
        let alternative = match value {
            Ordering::Less => 0,
            Ordering::Equal => 1,
            Ordering::Greater => 2,
        };
        Typed::assume(scott::construct(3, alternative, Fields::None, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Ordering, DecodeError> {
        let Constructed { alternative, .. } = scott::inspect(store, term, &FIELD_COUNTS)
            .map_err(|found| DecodeError::new(Shape::Comparison, found, term))?;
        Ok(match alternative {
            0 => Ordering::Less,
            1 => Ordering::Equal,
            _ => Ordering::Greater,
        })
    }
}
