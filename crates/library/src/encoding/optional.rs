//! Optional values: nothing, or just a value.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Shape, Step};
use super::scott::{self, Constructed, Fields};
use crate::typed::{Optional, Typed};

/// *Nothing* has no fields, *just* has one.
const FIELD_COUNTS: [u32; 2] = [0, 1];

const NOTHING: u32 = 0;
const JUST: u32 = 1;

/// *Nothing* is `λn s. n` and *just a* is `λn s. s a`, with the content
/// encoded in turn.
impl<A: Encoding> Encoding for Optional<A> {
    fn encode(value: &Option<A::Value>, store: &mut TermStore) -> Typed<Self> {
        let term = match value {
            None => scott::construct(2, NOTHING, Fields::None, store),
            Some(content) => {
                let content = A::encode(content, store).term();
                scott::construct(2, JUST, Fields::One(content), store)
            }
        };
        Typed::assume(term)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Option<A::Value>, DecodeError> {
        let Constructed { alternative, fields } = scott::inspect(store, term, &FIELD_COUNTS)
            .map_err(|found| DecodeError::new(Shape::Optional, found, term))?;
        match (alternative, fields) {
            (NOTHING, Fields::None) => Ok(None),
            (JUST, Fields::One(content)) => {
                A::decode(store, content).map(Some).map_err(|error| error.within(Step::Content))
            }
            _ => unreachable!("inspection checked the constructor against its field count"),
        }
    }
}
