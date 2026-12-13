//! Bytes made a text, as a decoder does at the end: every character of
//! UTF-8 kept, and every part that is none replaced by U+FFFD.
//!
//! Decoding tokens gives bytes, and a character of several bytes may be
//! cut between two tokens, so a run decodes its tokens into bytes, joins
//! them, and makes them a text only when it wants one.
//! [`utf8_repair`](Utf8s::repair) is that last step, Rust's
//! `String::from_utf8_lossy`, which the tokenizers of Hugging Face apply
//! after their decoders: a byte that starts no character is replaced, and
//! so is the longest start of a character that the next byte or the end
//! cuts short, the byte that cut it read again.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! // "é", its first byte again cut short by a space, and a byte that
//! // starts nothing.
//! let bytes = vec![0xC3, 0xA9, 0xC3, b' ', 0xFF];
//! let text = components.text.utf8.repair().apply_to(bytes, library.store_mut());
//! assert_eq!(text.reference(), Ok(&"é\u{FFFD} \u{FFFD}".to_owned()));
//! assert_eq!(library.evaluate(text.term(), Fuel::DEFAULT), Ok("é\u{FFFD} \u{FFFD}".to_owned()));
//! ```
//!
//! In a staged run the same is the component [`Repair`].

mod checks;
mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::evaluation::{Component, Evaluator, Passed};
use crate::reference::native::unary;
use crate::typed::{Byte, Function, List, Text};

component_group! {
    /// Bytes made a text.
    pub struct Utf8s {
        family: "text",
        group: "utf8",
        names: Naming::Prefixed(&["utf8"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The text of the bytes: every character of UTF-8 as it is, and
    /// U+FFFD for every part that is none, as `String::from_utf8_lossy`
    /// gives it.
    repair = "utf8_repair": Function<List<Byte>, Text>
        => unary(|bytes: Vec<u8>| repaired(&bytes)),
        checked with checks::byte_strings;
}

/// The text of `bytes`, as `utf8_repair` makes it.
fn repaired(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// `utf8_repair bytes`: the text of the bytes, every part that is no UTF-8
/// replaced by U+FFFD.
pub struct Repair;

impl Component for Repair {
    const NAME: &'static str = "utf8_repair";
    type Arguments = (List<Byte>,);
    type Result = Text;

    fn native<E: Evaluator>(_: &mut E, (bytes,): Passed<'_, Self>) -> Result<String, E::Error> {
        Ok(repaired(bytes))
    }
}
