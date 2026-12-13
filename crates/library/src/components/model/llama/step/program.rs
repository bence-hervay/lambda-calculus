//! The model made a program that reads its prompt and writes its
//! continuation as bytes, in the convention of binary lambda calculus.

use std::fmt;

use super::HeldModel;
use crate::TokenId;
use crate::components::text::blc::BlcStream;
use crate::components::text::token::HeldVocabulary;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Byte, Function, Optional, Pair, Token, Typed};

/// How [`program`] makes a model a program.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ProgramOptions {
    /// The most tokens the program writes.
    pub count: u64,
    /// The token that ends the continuation, which the program does not
    /// write; none, to write `count` tokens.
    pub end: Option<TokenId>,
    /// How many positions the model is run on before its window rolls.
    pub width: u64,
    /// How many of the latest tokens a roll feeds again, fewer than the
    /// width.
    pub keep: u64,
    /// The token a text begins with, before its prompt: llama2.c's is 1.
    pub begin: TokenId,
}

/// Why a model and its options make no program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProgramError {
    /// A roll would keep as many tokens as the window holds, or more.
    KeepNotBelowWidth {
        /// The tokens a roll keeps.
        keep: u64,
        /// The positions of the window.
        width: u64,
    },
    /// The window has more positions than the model has angles for.
    WiderThanContext {
        /// The positions of the window.
        width: u64,
        /// The positions of the model's context.
        context: u64,
    },
}

impl fmt::Display for ProgramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::KeepNotBelowWidth { keep, width } => write!(
                formatter,
                "a roll keeps {keep} tokens of a window of {width}, where it must keep fewer"
            ),
            Self::WiderThanContext { width, context } => write!(
                formatter,
                "a window of {width} positions is wider than the context of {context}"
            ),
        }
    }
}

impl std::error::Error for ProgramError {}

/// The program, applied to its options. Its input is the prompt; an empty
/// one is the token a text begins with alone, and the first token after it
/// loses a leading space, as llama2.c frames a text.
const PROGRAM: &str = "λmodel vocabulary count end size begin space input.
  (λbytes. (λrun. blc_from_bytes (bytes
        ((λout. out nil (λfirst rest. binary_equal first space rest out))
          (token_decode vocabulary (run nil)))
        (λfirst rest. token_decode vocabulary
          (run (token_encode vocabulary (cons space bytes))))))
    (λtokens. model_llama_window model (model_llama_empty model) count end size
      (cons begin tokens)))
  (blc_to_bytes input)";

/// The model and the vocabulary made a program that reads its prompt and
/// writes its continuation, both as bytes in the convention of binary
/// lambda calculus ([`BlcStream`]), as llama2.c frames a text:
///
/// ```text
/// λinput. blc_from_bytes (token_decode vocabulary
///     (model_llama_window model (model_llama_empty model) count end (pair width keep)
///         (cons begin (token_encode vocabulary (cons ' ' (blc_to_bytes input))))))
/// ```
///
/// The prompt follows the token a text begins with and a space, and an
/// empty prompt is that token alone, whose continuation loses a leading
/// space. The model chooses the token of the first greatest score, in a
/// window that rolls as `generate_window` does, until it chooses `end`,
/// which it leaves out, or has written `count` tokens.
///
/// The program is the term above applied to the model's held term, the
/// vocabulary's and the options; [`Library::link`] makes it one closed
/// term with every definition written once.
///
/// # Errors
///
/// Fails if a roll would keep `width` tokens or more, or if the window is
/// wider than the model's context, past which the model has no angles.
pub fn program(
    library: &mut Library,
    model: &HeldModel,
    vocabulary: &HeldVocabulary,
    options: ProgramOptions,
) -> Result<Typed<Function<BlcStream, BlcStream>>, ProgramError> {
    let ProgramOptions { count, end, width, keep, begin } = options;
    if keep >= width {
        return Err(ProgramError::KeepNotBelowWidth { keep, width });
    }
    let context = model.value().shape().context() as u64;
    if width > context {
        return Err(ProgramError::WiderThanContext { width, context });
    }
    let framing = library.parse(PROGRAM).expect("the program's text names definitions only");
    let store = library.store_mut();
    let size = (Natural::from(width), Natural::from(keep));
    let arguments = [
        model.term(store).term(),
        vocabulary.term(store).term(),
        Binary::encode(&Natural::from(count), store).term(),
        <Optional<Token>>::encode(&end, store).term(),
        <Pair<Binary, Binary>>::encode(&size, store).term(),
        Token::encode(&begin, store).term(),
        Byte::encode(&b' ', store).term(),
    ];
    let program =
        arguments.into_iter().fold(framing, |function, argument| store.app(function, argument));
    Ok(Typed::assume(program))
}
