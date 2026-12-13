//! Scott lists: empty, or a head and a tail.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep};
use super::scott::Constructors;
use crate::typed::{List, Signature, TermType, Typed};

/// The empty list has no fields, a cell has two.
pub(crate) const CONSTRUCTORS: Constructors<'static> = Constructors::new(&[0, 2]);

pub(crate) const EMPTY: u32 = 0;
pub(crate) const CELL: u32 = 1;

/// The empty list is `λn c. n`, and the list with head `h` and tail `t` is
/// `λn c. c h t`, with the elements encoded in turn.
///
/// Both directions walk the list with a loop, so its length is limited by
/// memory only.
impl<A: Encoding> Encoding for List<A> {
    fn encode(value: &Vec<A::Value>, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(write_list::<A>(value, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<A::Value>, DecodeError> {
        read_list::<A>(store, term, Self::signature)
    }
}

/// The list of the encoded `elements`.
pub(crate) fn write_list<A: Encoding>(elements: &[A::Value], store: &mut TermStore) -> TermId {
    let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
    for element in elements.iter().rev() {
        let element = A::encode(element, store).term();
        list = CONSTRUCTORS.construct(CELL, &[element, list], store);
    }
    list
}

/// The list of the terms `elements`, already encoded, in order.
pub(crate) fn write_list_of_terms(elements: &[TermId], store: &mut TermStore) -> TermId {
    let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
    for &element in elements.iter().rev() {
        list = CONSTRUCTORS.construct(CELL, &[element, list], store);
    }
    list
}

/// The elements of the list `term`. `expected` is the type to name where
/// the term is not a list at all: that of the list, or of whatever a list
/// represents.
pub(super) fn read_list<A: Encoding>(
    store: &TermStore,
    term: TermId,
    expected: fn() -> Signature,
) -> Result<Vec<A::Value>, DecodeError> {
    read_list_with(store, term, expected, |head| A::decode(store, head))
}

/// The elements of the list `term`, each read by `read`. `expected` is the
/// type to name where the term is not a list at all.
pub(crate) fn read_list_with<T>(
    store: &TermStore,
    term: TermId,
    expected: fn() -> Signature,
    mut read: impl FnMut(TermId) -> Result<T, DecodeError>,
) -> Result<Vec<T>, DecodeError> {
    let mut elements = Vec::new();
    let mut fields = Vec::new();
    let mut rest = term;
    loop {
        let alternative = CONSTRUCTORS.inspect(store, rest, &mut fields).map_err(|found| {
            let error = DecodeError::new(expected(), found, rest);
            if elements.is_empty() { error } else { error.within(DecodeStep::Tail(elements.len())) }
        })?;
        match (alternative, &fields[..]) {
            (EMPTY, []) => return Ok(elements),
            (CELL, &[head, tail]) => {
                let position = elements.len();
                let element =
                    read(head).map_err(|error| error.within(DecodeStep::Element(position)))?;
                elements.push(element);
                rest = tail;
            }
            _ => unreachable!("inspection checked the constructor against its field count"),
        }
    }
}
