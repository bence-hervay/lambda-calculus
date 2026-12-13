//! Text as terms: llama2.c's framing of a prompt and of a token, around
//! the library's `token_encode` and `token_decode` applied to the term of
//! the vocabulary.

use std::rc::Rc;

use lambda_library::components::text::token::specification::DecodeError;
use lambda_library::components::text::token::{Entry, TooManyNodes, Vocabulary, vocabulary_term};
use lambda_library::cost::NodeLimit;
use lambda_library::{
    Byte, Components, Function, Function2, Library, List, Specified, Token, Tokenizer, Typed,
};
use lambda_term::{TermId, TermStore};

use super::error::StagedError;
use super::recipe::{Part, Recipe};
use super::runner::Runner;
use super::step::Step;
use crate::journal::{ModelPart, RowRange, UnpackError, WeightSource, WeightsRef};
use crate::llama2c::{BEGINNING, END, EncodeOptions};
use crate::model::TokenId;

/// llama2.c's tokenizer as steps: [`encode`](Self::encode) and
/// [`decode`](Self::decode) give what [`llama2c::encode`] and
/// [`llama2c::decode`] give, with the library's components, applied to
/// the term of the vocabulary, doing the work of the library's
/// specification, and llama2.c's framing (the beginning and end tokens,
/// the space before a text, the space a token loses after the beginning)
/// done natively.
///
/// [`llama2c::encode`]: crate::llama2c::encode
/// [`llama2c::decode`]: crate::llama2c::decode
pub struct TokenSteps {
    vocabulary: Rc<Vocabulary>,
    limit: NodeLimit,
    tokenizer: Typed<Tokenizer>,
    encode_component: Typed<Function2<Tokenizer, List<Byte>, List<Token>>>,
    decode_component: Typed<Function2<Tokenizer, List<Token>, List<Byte>>>,
    encode: Specified<Function<List<Byte>, List<Token>>>,
    decode: Specified<Function<List<Token>, List<Byte>>>,
}

impl TokenSteps {
    /// The steps of `vocabulary`, whose term is made in `library`, the
    /// store that holds `components`, if it takes no more nodes than
    /// `limit`. Every step copies the components it needs from there into
    /// a store of its own.
    ///
    /// # Errors
    ///
    /// Fails, having made nothing, if the term of the vocabulary may take
    /// more nodes than `limit`.
    pub fn new(
        vocabulary: &Rc<Vocabulary>,
        library: &mut TermStore,
        components: &Components,
        limit: NodeLimit,
    ) -> Result<Self, TooManyNodes> {
        let tokenizer = vocabulary_term(vocabulary, library, limit)?;
        let token = &components.text.token;
        Ok(Self {
            vocabulary: Rc::clone(vocabulary),
            limit,
            tokenizer: tokenizer.term(),
            encode_component: token.encode().term(),
            decode_component: token.decode().term(),
            encode: token.encode().apply(&tokenizer, library),
            decode: token.decode().apply(&tokenizer, library),
        })
    }

    /// The vocabulary by reference: all its tokens.
    fn vocabulary_reference(&self) -> WeightsRef {
        WeightsRef {
            part: ModelPart::Vocabulary,
            rows: RowRange::first(self.vocabulary.token_count()),
        }
    }

    /// `component` applied to the vocabulary, by reference.
    fn function<A: lambda_library::TermType, B: lambda_library::TermType>(
        &self,
        recipe: &mut Recipe<'_>,
        name: &'static str,
        component: Typed<Function2<Tokenizer, A, B>>,
    ) -> Result<Part<Function<A, B>>, StagedError> {
        let component = recipe.component(name, component)?;
        let tokenizer = self.tokenizer;
        let vocabulary =
            recipe.weights(self.vocabulary_reference(), |building| building.import(tokenizer));
        Ok(recipe.apply(component, vocabulary))
    }

    /// The tokens of `text` as llama2.c makes them: the text after a
    /// space, encoded as a step of [`Step::TokenEncode`], between the
    /// beginning and end tokens that `options` asks for.
    ///
    /// # Errors
    ///
    /// Fails where the step fails.
    pub fn encode(
        &self,
        runner: &mut Runner,
        library: &Library,
        text: &[u8],
        options: EncodeOptions,
    ) -> Result<Vec<TokenId>, StagedError> {
        let mut tokens = Vec::with_capacity(text.len() + 3);
        if options.beginning {
            tokens.push(BEGINNING);
        }
        if !text.is_empty() {
            let mut spaced = Vec::with_capacity(text.len() + 1);
            spaced.push(b' ');
            spaced.extend_from_slice(text);
            let encode = self.encode_component;
            let function = |recipe: &mut Recipe<'_>| self.function(recipe, "token_encode", encode);
            tokens.extend(runner.apply(
                library,
                Step::TokenEncode,
                function,
                &self.encode,
                &spaced,
            )?);
        }
        if options.end {
            tokens.push(END);
        }
        Ok(tokens)
    }

    /// Appends the bytes of `token`, after `previous`, to `output`: its
    /// bytes decoded as a step of [`Step::TokenDecode`], without the
    /// leading space of a text or a special token that follows the
    /// beginning token.
    ///
    /// # Errors
    ///
    /// Fails, at position 0, if `token` is past the end of the vocabulary,
    /// and where the step fails.
    pub fn decode(
        &self,
        runner: &mut Runner,
        library: &Library,
        previous: TokenId,
        token: TokenId,
        output: &mut Vec<u8>,
    ) -> Result<(), StagedError> {
        let count = self.vocabulary.token_count();
        let entry =
            self.vocabulary.entry(token).ok_or(DecodeError { position: 0, token, count })?;
        let decode = self.decode_component;
        let function = |recipe: &mut Recipe<'_>| self.function(recipe, "token_decode", decode);
        let bytes =
            runner.apply(library, Step::TokenDecode, function, &self.decode, &vec![token])?;
        let bytes = match entry {
            Entry::Text { .. } | Entry::Special(_) if previous == BEGINNING => {
                bytes.strip_prefix(b" ").unwrap_or(&bytes)
            }
            Entry::Text { .. } | Entry::Special(_) | Entry::Byte(_) => &bytes,
        };
        output.extend_from_slice(bytes);
        Ok(())
    }
}

/// The vocabulary, the one part of the model's files a step of text
/// reads.
impl WeightSource for TokenSteps {
    fn weights(&self, weights: WeightsRef, store: &mut TermStore) -> Result<TermId, UnpackError> {
        if weights != self.vocabulary_reference() {
            return Err(UnpackError::NoWeights { weights });
        }
        match vocabulary_term(&self.vocabulary, store, self.limit) {
            Ok(tokenizer) => Ok(tokenizer.term().term()),
            Err(error) => Err(UnpackError::WeightsTooLarge {
                weights,
                nodes: error.nodes as u64,
                limit: error.limit,
            }),
        }
    }
}
