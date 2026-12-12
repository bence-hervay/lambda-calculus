//! The two runs of an operation, natively and as a term, and what is made
//! of them: the result they agree on, and the note on a run that stopped.

use std::fmt;
use std::rc::Rc;

use lambda_library::components::text::token::vocabulary_term;
use lambda_library::cost::NodeLimit;
use lambda_library::reference::Specified;
use lambda_library::typed::{Byte, List, Token, Typed};
use lambda_library::{
    Encoding, EvaluateError, Library, NormalizeError, Normalized, OutOfFuel, StandardLibrary,
    TokenId, Tokenizer, Tokens, Vocabulary,
};
use lambda_reduce::{Fuel, MachineMetrics};

use super::TokensError;
use crate::error::Error;
use crate::limit::Limit;
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What is done to an input.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Operation {
    /// Bytes to tokens.
    Encode,
    /// Tokens to bytes.
    Decode,
}

impl Operation {
    /// What its results are lists of: `token`, `byte`.
    #[must_use]
    pub const fn unit(self) -> &'static str {
        match self {
            Self::Encode => "token",
            Self::Decode => "byte",
        }
    }
}

/// `encoding`, `decoding`.
impl fmt::Display for Operation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Encode => "encoding",
            Self::Decode => "decoding",
        })
    }
}

/// A run as a term that ended: the value its normal form stands for, and
/// what the machine did to get there.
pub struct Ran<Value> {
    /// The value.
    pub value: Value,
    /// What the machine did.
    pub metrics: MachineMetrics,
}

/// A run as a term: its end, or the fuel it ran out of.
pub type AsTerm<Value> = Result<Ran<Value>, OutOfFuel>;

/// The vocabulary as a term, in a standard library that has the
/// components to apply to it.
pub struct Terms {
    library: Library,
    tokens: Tokens,
    tokenizer: Specified<Tokenizer>,
}

impl Terms {
    /// Makes `vocabulary` into a term, if it takes no more nodes than
    /// `nodes`.
    ///
    /// # Errors
    ///
    /// Fails if the term would take more.
    pub fn new(vocabulary: &Rc<Vocabulary>, nodes: Limit) -> Result<Self, TokensError> {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let limit = NodeLimit::nodes(usize::try_from(nodes.get()).unwrap_or(usize::MAX));
        let tokenizer = vocabulary_term(vocabulary, library.store_mut(), limit)
            .map_err(TokensError::TooManyNodes)?;
        Ok(Self { library, tokens: components.text.token, tokenizer })
    }

    /// The library the terms are in.
    pub fn library_mut(&mut self) -> &mut Library {
        &mut self.library
    }

    /// The term of the vocabulary.
    pub fn vocabulary(&self) -> Typed<Tokenizer> {
        self.tokenizer.term()
    }

    /// `token_encode` applied to the vocabulary and `bytes`: its normal
    /// form is the list of their tokens.
    pub fn encoding(&mut self, bytes: &[u8]) -> Typed<List<Token>> {
        let store = self.library.store_mut();
        let bytes = Typed::<List<Byte>>::encode(&bytes.to_vec(), store);
        self.tokens.encode().term().apply(self.tokenizer.term(), store).apply(bytes, store)
    }

    /// `token_decode` applied to the vocabulary and `tokens`: its normal
    /// form is the list of their bytes.
    pub fn decoding(&mut self, tokens: &[TokenId]) -> Typed<List<Byte>> {
        let store = self.library.store_mut();
        let tokens = Typed::<List<Token>>::encode(&tokens.to_vec(), store);
        self.tokens.decode().term().apply(self.tokenizer.term(), store).apply(tokens, store)
    }

    /// Reduces `term` with `fuel` and reads its normal form back.
    ///
    /// # Errors
    ///
    /// Fails if the term outgrows the machine, or its normal form is no
    /// value of `T`. Running out of fuel is no error: it is the run's end.
    pub fn run<T: Encoding>(
        &mut self,
        operation: Operation,
        term: Typed<T>,
        fuel: Fuel,
    ) -> Result<AsTerm<T::Value>, TokensError> {
        let refused = |error| TokensError::AsTerm { operation, error };
        match self.library.normalize(term.term(), fuel) {
            Ok(Normalized { term, metrics }) => match T::decode(self.library.store(), term) {
                Ok(value) => Ok(Ok(Ran { value, metrics })),
                Err(error) => Err(refused(EvaluateError::WrongShape { normal_form: term, error })),
            },
            Err(NormalizeError::OutOfFuel(out_of_fuel)) => Ok(Err(out_of_fuel)),
            Err(error) => Err(refused(EvaluateError::Normalize(error))),
        }
    }
}

/// The first place at which `natively` and `as_term` differ, and what each
/// has there, `None` past its end.
fn first_difference<'value, Value: PartialEq>(
    natively: &'value [Value],
    as_term: &'value [Value],
) -> Option<(usize, Option<&'value Value>, Option<&'value Value>)> {
    let position = natively
        .iter()
        .zip(as_term)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| natively.len().min(as_term.len()));
    let differ = position < natively.len().max(as_term.len());
    differ.then(|| (position, natively.get(position), as_term.get(position)))
}

/// The result of `operation`: the native one, or that of the term if only
/// it was carried out to its end; `None` if neither was. `describe` writes
/// an element of it for a message.
///
/// # Errors
///
/// Fails if both runs ended, with different results.
pub fn agreed<Value: PartialEq + Clone>(
    operation: Operation,
    natively: Option<Vec<Value>>,
    as_term: Option<&AsTerm<Vec<Value>>>,
    describe: impl Fn(&Value) -> String,
) -> Result<Option<Vec<Value>>, TokensError> {
    let as_term = match as_term {
        Some(Ok(ran)) => Some(&ran.value),
        Some(Err(_)) | None => None,
    };
    if let (Some(natively), Some(as_term)) = (&natively, as_term) {
        if let Some((position, native, term)) = first_difference(natively, as_term) {
            return Err(TokensError::Disagreement {
                operation,
                position,
                natively: native.map(&describe),
                as_term: term.map(&describe),
            });
        }
    }
    Ok(natively.or_else(|| as_term.cloned()))
}

/// The status after a run as a term of `operation`: success, or, if it ran
/// out of fuel, a note that says so and [`ExitStatus::Unfinished`].
///
/// # Errors
///
/// Fails if the note cannot be written.
pub fn status_of<Value>(
    operation: Operation,
    as_term: Option<&AsTerm<Value>>,
    streams: &mut Streams<'_>,
) -> Result<ExitStatus, Error> {
    let Some(Err(OutOfFuel { fuel })) = as_term else { return Ok(ExitStatus::Success) };
    let fuel = Limit::of(fuel.get());
    streams.note(format_args!(
        "as a term, the {operation} did not end within {fuel} beta-steps; --fuel sets the limit"
    ))?;
    Ok(ExitStatus::Unfinished)
}

/// A byte as the vocabulary files write it, for a message.
pub fn describe_byte(byte: &u8) -> String {
    format!("0x{byte:02X}")
}

/// A token, for a message.
pub fn describe_token(token: &TokenId) -> String {
    token.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_difference_is_where_the_elements_differ_or_one_list_ends() {
        assert_eq!(first_difference(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_difference::<u8>(&[], &[]), None);
        assert_eq!(first_difference(&[1, 2, 3], &[1, 5, 3]), Some((1, Some(&2), Some(&5))));
        assert_eq!(first_difference(&[1, 2], &[1, 2, 3]), Some((2, None, Some(&3))));
        assert_eq!(first_difference(&[1, 2, 3], &[]), Some((0, Some(&1), None)));
    }

    #[test]
    fn the_runs_agree_on_the_result_of_the_one_that_ended() {
        let ran = |value: Vec<u8>| Ok(Ran { value, metrics: MachineMetrics::default() });
        let out_of_fuel = Err(OutOfFuel { fuel: Fuel::steps(1) });
        let agree = |natively, as_term: Option<&AsTerm<Vec<u8>>>| {
            agreed(Operation::Decode, natively, as_term, describe_byte)
        };
        let (one, two) = (ran(vec![1]), ran(vec![2]));
        assert_eq!(agree(Some(vec![1]), Some(&one)).unwrap(), Some(vec![1]));
        assert_eq!(agree(None, Some(&two)).unwrap(), Some(vec![2]));
        assert_eq!(agree(Some(vec![3]), Some(&out_of_fuel)).unwrap(), Some(vec![3]));
        assert_eq!(agree(None, Some(&out_of_fuel)).unwrap(), None);
        assert_eq!(agree(Some(vec![4]), None).unwrap(), Some(vec![4]));
        let error = agree(Some(vec![1, 2]), Some(&one)).unwrap_err();
        assert_eq!(
            error.to_string(),
            "decoding natively and as a term differ at byte 1: 0x02 natively and the end as a term"
        );
    }
}
