//! The markers of text: bytes, texts, tokens, and the vocabularies that
//! turn one into the other.

use std::rc::Rc;

use super::{Binary, List, Represented, Signature, TermType};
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
