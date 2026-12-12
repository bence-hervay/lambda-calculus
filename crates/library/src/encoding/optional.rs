//! Optional values: nothing, or just a value.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep};
use super::scott::Constructors;
use crate::typed::{Optional, TermType, Typed};

/// *Nothing* has no fields, *just* has one.
pub(crate) const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0, 1]);

pub(crate) const NOTHING: u32 = 0;
pub(crate) const JUST: u32 = 1;

/// *Nothing* is `λn s. n` and *just a* is `λn s. s a`, with the content
/// encoded in turn.
impl<A: Encoding> Encoding for Optional<A> {
    fn encode(value: &Option<A::Value>, store: &mut TermStore) -> Typed<Self> {
        let term = match value {
            None => CONSTRUCTORS.construct(NOTHING, &[], store),
            Some(content) => {
                let content = A::encode(content, store).term();
                CONSTRUCTORS.construct(JUST, &[content], store)
            }
        };
        Typed::assume(term)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Option<A::Value>, DecodeError> {
        let mut fields = Vec::new();
        let alternative = CONSTRUCTORS
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        match (alternative, &fields[..]) {
            (NOTHING, []) => Ok(None),
            (JUST, &[content]) => A::decode(store, content)
                .map(Some)
                .map_err(|error| error.within(DecodeStep::Content)),
            _ => unreachable!("inspection checked the constructor against its field count"),
        }
    }
}
