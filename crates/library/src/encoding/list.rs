//! Scott lists: empty, or a head and a tail.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Shape, Step};
use super::scott::{self, Constructed, Fields};
use crate::typed::{List, Typed};

/// The empty list has no fields, a cell has two.
const FIELD_COUNTS: [u32; 2] = [0, 2];

const EMPTY: u32 = 0;
const CELL: u32 = 1;

/// The empty list is `λn c. n`, and the list with head `h` and tail `t` is
/// `λn c. c h t`, with the elements encoded in turn.
///
/// Both directions walk the list with a loop, so its length is limited by
/// memory only.
impl<A: Encoding> Encoding for List<A> {
    fn encode(value: &Vec<A::Value>, store: &mut TermStore) -> Typed<Self> {
        let mut list = scott::construct(2, EMPTY, Fields::None, store);
        for element in value.iter().rev() {
            let element = A::encode(element, store).term();
            list = scott::construct(2, CELL, Fields::Two(element, list), store);
        }
        Typed::assume(list)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<A::Value>, DecodeError> {
        let mut elements = Vec::new();
        let mut rest = term;
        loop {
            let Constructed { alternative, fields } = scott::inspect(store, rest, &FIELD_COUNTS)
                .map_err(|found| {
                    let error = DecodeError::new(Shape::List, found, rest);
                    if elements.is_empty() {
                        error
                    } else {
                        error.within(Step::Tail(elements.len()))
                    }
                })?;
            match (alternative, fields) {
                (EMPTY, Fields::None) => return Ok(elements),
                (CELL, Fields::Two(head, tail)) => {
                    let position = elements.len();
                    let element = A::decode(store, head)
                        .map_err(|error| error.within(Step::Element(position)))?;
                    elements.push(element);
                    rest = tail;
                }
                _ => unreachable!("inspection checked the constructor against its field count"),
            }
        }
    }
}
