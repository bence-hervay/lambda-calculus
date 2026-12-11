//! Pairs: two values handed to whoever asks.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Shape, Step};
use super::scott::{self, Constructed, Fields};
use crate::typed::{Pair, Typed};

/// The single constructor has two fields.
const FIELD_COUNTS: [u32; 1] = [2];

/// The pair of `a` and `b` is `λs. s a b`, with both components encoded in
/// turn.
impl<A: Encoding, B: Encoding> Encoding for Pair<A, B> {
    fn encode(value: &(A::Value, B::Value), store: &mut TermStore) -> Typed<Self> {
        let first = A::encode(&value.0, store).term();
        let second = B::encode(&value.1, store).term();
        Typed::assume(scott::construct(1, 0, Fields::Two(first, second), store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<(A::Value, B::Value), DecodeError> {
        let Constructed { fields, .. } = scott::inspect(store, term, &FIELD_COUNTS)
            .map_err(|found| DecodeError::new(Shape::Pair, found, term))?;
        let Fields::Two(first, second) = fields else {
            unreachable!("inspection checked the constructor against its field count");
        };
        let first = A::decode(store, first).map_err(|error| error.within(Step::First))?;
        let second = B::decode(store, second).map_err(|error| error.within(Step::Second))?;
        Ok((first, second))
    }
}
