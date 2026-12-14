//! The model made a program that reads its prompt and writes it with its
//! continuation as bytes, in the convention of binary lambda calculus, or
//! shows them on a sink.

use std::fmt;

use lambda_term::TermId;

use super::HeldModel;
use crate::TokenId;
use crate::components::control::generate;
use crate::components::text::blc::BlcStream;
use crate::components::text::token::HeldVocabulary;
use crate::encoding::Encoding;
use crate::evaluation::{Component, HeldTerm};
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Byte, Function, List, Optional, Pair, TermType, Token, Typed};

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

/// The program, applied to what it shows its text on and to its options:
/// `append`, which shows bytes on what is shown, `strict`, the force of
/// what is shown, `empty`, what is shown at first, and `finish`, which
/// makes the normal form from the space,
/// the input and what is shown at the end. Its input is the prompt; an
/// empty one is the token a text begins with alone. What is shown is the
/// prompt as it was read, and then every token the model puts out.
const PROGRAM: &str =
    "λmodel vocabulary append strict empty finish count end size begin space input.
  (λbytes. finish space bytes
      (model_llama_shown model (pair (generate_show (token_decode vocabulary) append) strict)
        (append empty bytes) count end size
        (cons begin (bytes nil (λfirst rest. token_encode vocabulary (cons space bytes))))
        (λtokens shown. shown)))
  (blc_to_bytes input)";

/// What makes the bytes the program writes from what it shows: the bytes
/// in the convention of binary lambda calculus, after an empty prompt
/// without their leading space, as llama2.c frames a text.
const WRITTEN: &str = "λspace bytes text. blc_from_bytes
  (bytes (text nil (λfirst rest. binary_equal first space rest text)) (λfirst rest. text))";

/// The model and the vocabulary made a program that reads its prompt and
/// writes it with its continuation, both as bytes in the convention of
/// binary lambda calculus ([`BlcStream`]), as llama2.c frames a text and
/// prints it:
///
/// ```text
/// λinput. (λbytes. blc_from_bytes (second
///     (model_llama_shown model
///         (pair (generate_show (token_decode vocabulary) append) force_nothing)
///         (append nil bytes) count end (pair width keep)
///         (cons begin (token_encode vocabulary (cons ' ' bytes))))))
///   (blc_to_bytes input)
/// ```
///
/// The loop shows its text on a list of bytes: the prompt first, as it was
/// read, and then every token it puts out, and the program writes what is
/// shown at the end. The bytes are not forced as they are shown: nothing
/// reads them before the end, and an append copies the text it is
/// applied to, so that forcing them would only walk them again. The prompt follows the token a text begins with and
/// a space, and an empty prompt is that token alone, whose continuation
/// loses a leading space. The model chooses the token of the first
/// greatest score, in a window that rolls as `generate_window` does,
/// until it chooses `end`, which it leaves out, or has written `count`
/// tokens. [`shown_program`] is the same program showing its text on
/// another sink, a display, whose last state is its normal form.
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
    let sink = Sink {
        append: library.parse("append").expect("the library has `append`"),
        strict: library.parse("force_nothing").expect("the library has `force_nothing`"),
        empty: <List<Byte>>::encode(&Vec::new(), library.store_mut()).term(),
        finish: library.parse(WRITTEN).expect("the finish names definitions only"),
    };
    framed(library, model, vocabulary, &sink, options)
}

/// The program [`program`] makes, showing its text on the sink `K`: what
/// `held` holds for its append, and `empty`, what is shown at first,
/// which the sink's force forces after every token. Its normal form is
/// what is shown at the end, the prompt as it was read and then every
/// token the model put out: a display's page for a display's text writer,
/// a term to draw rather than bytes to write.
///
/// # Errors
///
/// Fails as [`program`] does.
///
/// # Panics
///
/// Panics if the library lacks the sink's append or its force, or if
/// `held` was built in another store.
pub fn shown_program<K: generate::Sink>(
    library: &mut Library,
    model: &HeldModel,
    vocabulary: &HeldVocabulary,
    held: &HeldTerm<K::Value, K::Held>,
    empty: &<K::State as TermType>::Value,
    options: ProgramOptions,
) -> Result<Typed<Function<BlcStream, K::State>>, ProgramError> {
    let name = <K::Append as Component>::NAME;
    let append = library.lookup(name).unwrap_or_else(|| panic!("the library has no `{name}`"));
    let strict =
        library.lookup(K::FORCE).unwrap_or_else(|| panic!("the library has no `{}`", K::FORCE));
    let store = library.store_mut();
    let append = store.app(append, held.term(store).term());
    let sink = Sink {
        append,
        strict,
        empty: K::State::encode(empty, store).term(),
        finish: library.parse("λspace bytes shown. shown").expect("a closed term"),
    };
    framed(library, model, vocabulary, &sink, options).map(|program| Typed::assume(program.term()))
}

/// What a program shows its text on, as terms.
struct Sink {
    append: TermId,
    strict: TermId,
    empty: TermId,
    finish: TermId,
}

/// [`PROGRAM`] applied to `sink`, the model, the vocabulary and the
/// options.
fn framed(
    library: &mut Library,
    model: &HeldModel,
    vocabulary: &HeldVocabulary,
    sink: &Sink,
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
        sink.append,
        sink.strict,
        sink.empty,
        sink.finish,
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
