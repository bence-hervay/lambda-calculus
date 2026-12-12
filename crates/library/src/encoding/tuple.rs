//! Tuples: a fixed number of fields in one constructor.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep};
use super::scott::Constructors;
use crate::typed::{TermType, Tuple, Typed};

/// The number of fields as the count of a constructor's fields.
///
/// A tuple of more than `u32::MAX` fields does not compile.
const fn field_count<const N: usize>() -> u32 {
    assert!(N <= u32::MAX as usize, "a tuple has at most u32::MAX fields");
    N as u32
}

/// The single constructor of a tuple of `N` fields.
pub(crate) const fn constructors<const N: usize>() -> Constructors<'static> {
    const fn counts<const N: usize>() -> &'static [u32] {
        struct Counts<const N: usize>;
        impl<const N: usize> Counts<N> {
            const COUNTS: [u32; 1] = [field_count::<N>()];
        }
        &Counts::<N>::COUNTS
    }
    Constructors::new(counts::<N>())
}

/// The tuple of `a`, `b` and `c` is `λs. s a b c`, with the fields encoded
/// in turn; the tuple without fields is `λs. s`.
impl<A: Encoding, const N: usize> Encoding for Tuple<A, N> {
    fn encode(value: &[A::Value; N], store: &mut TermStore) -> Typed<Self> {
        let fields: Vec<TermId> =
            value.iter().map(|field| A::encode(field, store).term()).collect();
        Typed::assume(constructors::<N>().construct(0, &fields, store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<[A::Value; N], DecodeError> {
        let mut fields = Vec::new();
        constructors::<N>()
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let values = fields
            .iter()
            .zip(0..)
            .map(|(&field, position)| {
                A::decode(store, field).map_err(|error| {
                    error.within(DecodeStep::Field { constructor: "tuple", position })
                })
            })
            .collect::<Result<Vec<A::Value>, DecodeError>>()?;
        Ok(values
            .try_into()
            .unwrap_or_else(|_| unreachable!("inspection checked the number of fields")))
    }
}
