//! Text as terms: llama2.c's framing of a prompt and of a token, around
//! the library's `token_encode` and `token_decode` applied to the term of
//! the vocabulary.

use std::rc::Rc;

use lambda_library::components::text::token::specification::DecodeError;
use lambda_library::components::text::token::{Entry, TooManyNodes, Vocabulary, vocabulary_term};
use lambda_library::cost::NodeLimit;
use lambda_library::{Byte, Components, Function, List, Specified, Token};
use lambda_term::TermStore;

use super::error::StagedError;
use super::runner::Runner;
use super::step::Step;
use super::value::Staged;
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
    encode: Specified<Function<List<Byte>, List<Token>>>,
    decode: Specified<Function<List<Token>, List<Byte>>>,
}

impl TokenSteps {
    /// The steps of `vocabulary`, whose term is made in `store`, which
    /// holds `components`, if it takes no more nodes than `limit`.
    ///
    /// # Errors
    ///
    /// Fails, having made nothing, if the term of the vocabulary may take
    /// more nodes than `limit`.
    pub fn new(
        vocabulary: &Rc<Vocabulary>,
        store: &mut TermStore,
        components: &Components,
        limit: NodeLimit,
    ) -> Result<Self, TooManyNodes> {
        let tokenizer = vocabulary_term(vocabulary, store, limit)?;
        let token = &components.text.token;
        Ok(Self {
            vocabulary: Rc::clone(vocabulary),
            encode: token.encode().apply(&tokenizer, store),
            decode: token.decode().apply(&tokenizer, store),
        })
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
        store: &mut TermStore,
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
            let mut spaced = Staged::native(spaced);
            let encoded = runner.apply(store, Step::TokenEncode, &self.encode, &mut spaced)?;
            tokens.extend(encoded.into_value());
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
        store: &mut TermStore,
        previous: TokenId,
        token: TokenId,
        output: &mut Vec<u8>,
    ) -> Result<(), StagedError> {
        let count = self.vocabulary.token_count();
        let entry =
            self.vocabulary.entry(token).ok_or(DecodeError { position: 0, token, count })?;
        let mut tokens = Staged::native(vec![token]);
        let bytes = runner.apply(store, Step::TokenDecode, &self.decode, &mut tokens)?.into_value();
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
