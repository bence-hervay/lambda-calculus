//! Pairs: two values handed to whoever asks.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep};
use super::scott::Constructors;
use crate::typed::{Pair, TermType, Typed};

/// The single constructor has two fields.
pub(crate) const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[2]);

/// The pair of `a` and `b` is `λs. s a b`, with both components encoded in
/// turn.
impl<A: Encoding, B: Encoding> Encoding for Pair<A, B> {
    fn encode(value: &(A::Value, B::Value), store: &mut TermStore) -> Typed<Self> {
        let first = A::encode(&value.0, store).term();
        let second = B::encode(&value.1, store).term();
        Typed::assume(CONSTRUCTORS.construct(0, &[first, second], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<(A::Value, B::Value), DecodeError> {
        let mut fields = Vec::new();
        CONSTRUCTORS
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let [first, second] = fields[..] else {
            unreachable!("inspection checked the constructor against its field count");
        };
        let first = A::decode(store, first).map_err(|error| error.within(DecodeStep::First))?;
        let second = B::decode(store, second).map_err(|error| error.within(DecodeStep::Second))?;
        Ok((first, second))
    }
}
