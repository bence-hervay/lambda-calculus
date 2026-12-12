//! Words: strings of a fixed number of bits.

use lambda_term::{TermId, TermStore};

use super::Encoding;
use super::binary::{read_bits, write_bits};
use super::error::{DecodeError, Found};
use crate::number::Natural;
use crate::typed::number::word_bits;
use crate::typed::{TermType, Typed, Word};

/// A word is written as the string of its `N` bits, least significant
/// first, with the constructors of the binary numerals: the word of four
/// bits for two is `λe z o. z (λe z o. o (λe z o. z (λe z o. z (λe z o. e))))`.
/// A string of any other length is not a word of `N` bits
/// ([`Found::Width`]).
///
/// # Panics
///
/// [`encode`](Encoding::encode) panics if the value is not below 2ᴺ, which
/// no word of `N` bits holds.
impl<const N: usize> Encoding for Word<N> {
    fn encode(value: &Natural, store: &mut TermStore) -> Typed<Self> {
        let bits = word_bits::<N>(value);
        Typed::assume(write_bits(bits.into_iter().rev(), store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Natural, DecodeError> {
        let read = read_bits(store, term, Self::signature, None)?;
        if read.bits.len() == N {
            Ok(Natural::from_bits(read.bits))
        } else {
            let found = Found::Width { expected: N as u64, found: read.bits.len() as u64 };
            Err(DecodeError::new(Self::signature(), found, term))
        }
    }
}
