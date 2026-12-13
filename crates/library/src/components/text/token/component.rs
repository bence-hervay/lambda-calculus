//! Encoding and decoding as components of a staged run, the vocabulary
//! held under its name with its term built once.

use std::rc::Rc;

use lambda_term::{NodeLimit, TermStore};

use super::{TokenId, TooManyNodes, Vocabulary, specification, vocabulary_term};
use crate::evaluation::{Built, Component, Evaluator, Held, HeldName, HeldTerm, Passed};
use crate::typed::{Byte, List, Token, Tokenizer};

/// A vocabulary held under its name, with its term built once, by
/// [`hold`].
pub type HeldVocabulary = HeldTerm<Rc<Vocabulary>, Tokenizer>;

/// `vocabulary` held as `name`, its term built in `store`: the store of
/// the staged run that passes it to [`Encode`] and [`Decode`].
///
/// # Errors
///
/// Fails with [`TooManyNodes`], having built nothing, if the term would
/// add more than `limit` nodes.
pub fn hold(
    name: HeldName,
    vocabulary: Rc<Vocabulary>,
    store: &mut TermStore,
    limit: NodeLimit,
) -> Result<HeldVocabulary, TooManyNodes> {
    let term = vocabulary_term(&vocabulary, store, limit)?.term();
    Ok(HeldTerm::new(Held::new(name, vocabulary), term, store))
}

/// `token_encode vocabulary bytes`: the tokens of a byte string, as
/// [`specification::encode`] gives them.
pub struct Encode;

impl Component for Encode {
    const NAME: &'static str = "token_encode";
    type Arguments = (Built<Rc<Vocabulary>, Tokenizer>, List<Byte>);
    type Result = List<Token>;

    fn native<E: Evaluator>(
        _: &mut E,
        (vocabulary, bytes): Passed<'_, Self>,
    ) -> Result<Vec<TokenId>, E::Error> {
        Ok(specification::encode(vocabulary.value(), bytes))
    }
}

/// `token_decode vocabulary tokens`: the bytes of every token, nothing for
/// a number that is no token, as [`specification::decode_total`] gives
/// them.
pub struct Decode;

impl Component for Decode {
    const NAME: &'static str = "token_decode";
    type Arguments = (Built<Rc<Vocabulary>, Tokenizer>, List<Token>);
    type Result = List<Byte>;

    fn native<E: Evaluator>(
        _: &mut E,
        (vocabulary, tokens): Passed<'_, Self>,
    ) -> Result<Vec<u8>, E::Error> {
        Ok(specification::decode_total(vocabulary.value(), tokens))
    }
}
