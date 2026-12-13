//! The markers of text: bytes, texts, tokens, the vocabularies that turn
//! one into the other, the splitters that cut a text before, and whole
//! tokenizers.

use std::rc::Rc;

use super::{Binary, List, Represented, Signature, TermType};
use crate::components::text::pipeline::Pipeline;
use crate::components::text::split::SplitStep;
use crate::components::text::token;
use crate::number::Natural;

/// A byte: the [`Binary`] numeral of a number below 256. The native value
/// is a `u8`.
pub struct Byte(());

/// A token: the [`Binary`] numeral of its number. The native value is a
/// [`TokenId`](token::TokenId).
pub struct Token(());

/// A vocabulary as a term, which is all a tokenizer needs: the tables that
/// the components of [`token`] read, made
/// by [`vocabulary_term`](token::vocabulary_term). Its tables give a value
/// to every key, so it has no normal form and no encoding: it is checked
/// through the tokens it encodes and decodes. The native value is the
/// [`Vocabulary`](token::Vocabulary), shared.
pub struct Tokenizer(());

/// A text: the list of its bytes, which are UTF-8. The native value is a
/// `String`.
pub struct Text(());

/// A splitter as a term, which cuts a text into the pieces a tokenizer
/// encodes each on its own: the automaton that reads characters out of
/// UTF-8 and the steps that [`split`](crate::components::text::split)
/// reads, made by
/// [`split_term`](crate::components::text::split::split_term). It is
/// checked through the pieces it cuts, not decoded. The native value is
/// the list of its steps.
pub struct Splitter(());

/// A whole tokenizer as a term, from text to tokens and back: the terms of
/// its vocabulary and its splitter and a table of its special tokens, made
/// by [`pipeline_term`](crate::components::text::pipeline::pipeline_term).
/// Its vocabulary has no normal form, and so it has none: it is checked
/// through the tokens it encodes and the bytes it decodes. The native
/// value is the [`Pipeline`], shared.
pub struct TextTokenizer(());

impl TermType for Byte {
    type Value = u8;

    fn signature() -> Signature {
        Signature::named("Byte")
    }
}

impl TermType for Token {
    type Value = token::TokenId;

    fn signature() -> Signature {
        Signature::named("Token")
    }
}

impl TermType for Tokenizer {
    type Value = Rc<token::Vocabulary>;

    fn signature() -> Signature {
        Signature::named("Tokenizer")
    }
}

impl TermType for Text {
    type Value = String;

    fn signature() -> Signature {
        Signature::named("Text")
    }
}

impl TermType for Splitter {
    type Value = Vec<SplitStep>;

    fn signature() -> Signature {
        Signature::named("Splitter")
    }
}

impl TermType for TextTokenizer {
    type Value = Rc<Pipeline>;

    fn signature() -> Signature {
        Signature::named("TextTokenizer")
    }
}

/// A byte is the numeral of its value.
impl Represented for Byte {
    type Representation = Binary;

    fn represent(value: u8) -> Natural {
        Natural::from(u64::from(value))
    }
}

/// A token is the numeral of its number.
impl Represented for Token {
    type Representation = Binary;

    fn represent(value: token::TokenId) -> Natural {
        Natural::from(u64::from(value.get()))
    }
}

/// A text is the list of its bytes.
impl Represented for Text {
    type Representation = List<Byte>;

    fn represent(value: String) -> Vec<u8> {
        value.into_bytes()
    }
}
