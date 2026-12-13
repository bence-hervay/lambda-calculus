//! Bytes in the convention of binary lambda calculus: the input and the
//! output of a program in its byte-oriented form, made bytes and text of
//! the library and back.
//!
//! John Tromp writes a byte as the list of its eight bits, the most
//! significant first, the bit 0 `λx y. x` and the bit 1 `λx y. y`, a list
//! made of pairs `λz. z head tail` and ending in `λx y. y`; a program reads
//! the list of such bytes and reduces to another. [`BlcByte`] and
//! [`BlcStream`] are those two types, written and read by
//! [`lambda_syntax::blc::stream`]. The library's [`Byte`] is a binary
//! numeral and its lists are Scott lists, so a program built of the
//! library's components converts its input first and its output last:
//!
//! ```text
//! λinput. blc_from_bytes (… (blc_to_bytes input))
//! ```
//!
//! [`blc_to_text`](Blcs::to_text) makes the bytes a [`Text`] as
//! [`utf8_repair`](crate::components::text::utf8::Utf8s::repair) does, every
//! part that is no UTF-8 replaced.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let blcs = &components.text.blc;
//! let stream = blcs.from_text().apply_to("hé".to_owned(), library.store_mut());
//! assert_eq!(library.evaluate(stream.term(), Fuel::DEFAULT), Ok(b"h\xC3\xA9".to_vec()));
//! let text = blcs.to_text().apply_to(b"h\xC3".to_vec(), library.store_mut());
//! assert_eq!(library.evaluate(text.term(), Fuel::DEFAULT), Ok("h\u{FFFD}".to_owned()));
//! ```

mod checks;
mod laws;
#[cfg(test)]
mod tests;
mod types;

pub use self::types::{BlcByte, BlcStream};
use crate::component_group;
use crate::components::Naming;
use crate::evaluation::{Component, Evaluator, Passed};
use crate::reference::native::unary;
use crate::typed::{Byte, Function, List, Text};

component_group! {
    /// Bytes and text of the library to the convention of binary lambda
    /// calculus and back.
    pub struct Blcs {
        family: "text",
        group: "blc",
        names: Naming::Prefixed(&["blc"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The byte a numeral is, its bits the most significant first.
    from_byte = "blc_from_byte": Function<Byte, BlcByte>
        => unary(|byte: u8| byte),
        checked with checks::every_byte;

    /// The numeral of a byte.
    to_byte = "blc_to_byte": Function<BlcByte, Byte>
        => unary(|byte: u8| byte),
        checked with checks::every_blc_byte;

    /// The stream of a list of bytes.
    from_bytes = "blc_from_bytes": Function<List<Byte>, BlcStream>
        => unary(|bytes: Vec<u8>| bytes),
        checked with checks::byte_lists;

    /// The list of bytes of a stream.
    to_bytes = "blc_to_bytes": Function<BlcStream, List<Byte>>
        => unary(|bytes: Vec<u8>| bytes),
        checked with checks::streams;

    /// The stream of a text's bytes.
    from_text = "blc_from_text": Function<Text, BlcStream>
        => unary(|text: String| text.into_bytes()),
        checked with checks::texts;

    /// The text of a stream, every part that is no UTF-8 replaced.
    to_text = "blc_to_text": Function<BlcStream, Text>
        => unary(|bytes: Vec<u8>| String::from_utf8_lossy(&bytes).into_owned()),
        checked with checks::streams;
}

/// `blc_to_bytes input`: the bytes a program reads, as a list of the
/// library's bytes.
pub struct ToBytes;

impl Component for ToBytes {
    const NAME: &'static str = "blc_to_bytes";
    type Arguments = (BlcStream,);
    type Result = List<Byte>;

    fn native<E: Evaluator>(_: &mut E, (bytes,): Passed<'_, Self>) -> Result<Vec<u8>, E::Error> {
        Ok(bytes.clone())
    }
}

/// `blc_from_bytes bytes`: a list of the library's bytes as what a
/// program writes.
pub struct FromBytes;

impl Component for FromBytes {
    const NAME: &'static str = "blc_from_bytes";
    type Arguments = (List<Byte>,);
    type Result = BlcStream;

    fn native<E: Evaluator>(_: &mut E, (bytes,): Passed<'_, Self>) -> Result<Vec<u8>, E::Error> {
        Ok(bytes.clone())
    }
}
