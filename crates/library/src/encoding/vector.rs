//! Vectors: lists whose length is part of their type.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, Found};
use super::list::{read_list, write_list};
use crate::typed::{TermType, Typed, Vector};

/// A vector is written as the [`List`](crate::typed::List) of its elements
/// and read back as one, after which the number of elements must be the
/// `N` of the type ([`Found::Length`]).
impl<A: Encoding, const N: usize> Encoding for Vector<A, N> {
    fn encode(value: &[A::Value; N], store: &mut TermStore) -> Typed<Self> {
        Typed::assume(write_list::<A>(value, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<[A::Value; N], DecodeError> {
        let elements = read_list::<A>(store, term, Self::signature)?;
        <[A::Value; N]>::try_from(elements).map_err(|elements| {
            let found = Found::Length { expected: N as u64, found: elements.len() as u64 };
            DecodeError::new(Self::signature(), found, term)
        })
    }
}
