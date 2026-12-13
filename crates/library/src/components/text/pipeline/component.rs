//! A whole tokenizer as components of a staged run, held under its name
//! with its term built once.

use std::rc::Rc;

use lambda_term::{NodeLimit, TermStore};

use super::{Pipeline, pipeline_term};
use crate::components::text::token::specification::decode_total;
use crate::components::text::token::{TokenId, TooManyNodes};
use crate::evaluation::{Built, Component, Evaluator, Held, HeldName, HeldTerm, Passed};
use crate::typed::{Byte, List, Text, TextTokenizer, Token};

/// A tokenizer held under its name, with its term built once, by [`hold`].
pub type HeldPipeline = HeldTerm<Rc<Pipeline>, TextTokenizer>;

/// `pipeline` held as `name`, its term built in `store`: the store of the
/// staged run that passes it to [`Encode`] and [`Decode`].
///
/// # Errors
///
/// Fails with [`TooManyNodes`], having built nothing, if the term would add
/// more than `limit` nodes.
pub fn hold(
    name: HeldName,
    pipeline: Rc<Pipeline>,
    store: &mut TermStore,
    limit: NodeLimit,
) -> Result<HeldPipeline, TooManyNodes> {
    let term = pipeline_term(&pipeline, store, limit)?.term();
    Ok(HeldTerm::new(Held::new(name, pipeline), term, store))
}

/// `pipeline_encode tokenizer text`: the tokens of a text, as
/// [`Pipeline::encode`] gives them.
pub struct Encode;

impl Component for Encode {
    const NAME: &'static str = "pipeline_encode";
    type Arguments = (Built<Rc<Pipeline>, TextTokenizer>, Text);
    type Result = List<Token>;

    fn native<E: Evaluator>(
        _: &mut E,
        (pipeline, text): Passed<'_, Self>,
    ) -> Result<Vec<TokenId>, E::Error> {
        Ok(pipeline.value().encode(text))
    }
}

/// `pipeline_decode tokenizer tokens`: the bytes of every token, nothing
/// for a number that is no token, as
/// [`decode_total`](crate::components::text::token::specification::decode_total)
/// gives them.
pub struct Decode;

impl Component for Decode {
    const NAME: &'static str = "pipeline_decode";
    type Arguments = (Built<Rc<Pipeline>, TextTokenizer>, List<Token>);
    type Result = List<Byte>;

    fn native<E: Evaluator>(
        _: &mut E,
        (pipeline, tokens): Passed<'_, Self>,
    ) -> Result<Vec<u8>, E::Error> {
        Ok(decode_total(pipeline.value().vocabulary(), tokens))
    }
}
