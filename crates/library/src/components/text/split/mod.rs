//! Splitting text into pieces before it is encoded, as a released
//! tokenizer does between finding its special tokens and merging.
//!
//! A byte-level BPE tokenizer does not merge across the whole of a text:
//! it first finds its [special tokens](SpecialTokens), then cuts the text
//! between them into pieces by the classes of their characters, and
//! encodes each piece on its own. The cutting is a sequence of
//! [`SplitStep`]s, each of which cuts every piece the one before made;
//! the tokenizer of `SmolLM2` cuts off every digit and then cuts by the
//! pattern of GPT-2, and that of Llama 3 and of `BitNet` by a pattern of
//! its own.
//!
//! The classes follow the Unicode version of the tokenizer they reproduce,
//! not that of the compiler: [`CharacterClass`] is that of the regular
//! expressions of Hugging Face's tokenizers, and [`is_digit`] that of its
//! `Digits`. Their tables are generated from the files of the Unicode
//! Character Database that `lambda-corpus` vendors, by
//! `cargo run -p lambda-library --example unicode_tables`, and a test
//! holds them to those files.
//!
//! Text here is a `str`, as for the tokenizers reproduced, which take
//! nothing else.
//!
//! # The term
//!
//! [`split_term`] makes the term of a splitter, a [`Splitter`], and the
//! component `split_pieces s text` cuts a [`Text`] into its pieces, each a
//! list of bytes, as [`split`] does. The term reads the characters of the
//! text out of its bytes with an automaton made natively from the tables:
//! a state for every distinct way the rest of a character can go, each a
//! trie from a byte to the next state or to the kind of the character
//! that the byte ends. A kind is what the steps ask of a character: its
//! [`CharacterClass`], whether it is a digit, whether it is the space or
//! the apostrophe, and whether it is a line break. The steps are written
//! in the definitions of the group: Digits takes runs of characters that
//! are not digits, and each pattern is the cases of its scanner, each
//! piece found by looking at the characters that start it and taking the
//! longest run of a class.

mod checks;
mod class;
mod digits;
mod gpt2;
mod laws;
mod llama3;
mod special;
mod step;
mod tables;
mod term;
#[cfg(test)]
mod tests;

pub use self::class::{CharacterClass, is_digit};
pub use self::special::{Piece, SpecialTokens, SpecialTokensError};
pub use self::step::{SplitStep, split};
pub(in crate::components::text) use self::term::{Automaton, Shared, build as build_splitter};
pub use self::term::{split_term, split_term_nodes};

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::binary;
use crate::typed::{Byte, Function2, List, Splitter, Text};

component_group! {
    /// Cutting a text into the pieces that a tokenizer encodes each on its
    /// own.
    pub struct Splits {
        family: "text",
        group: "split",
        names: Naming::Prefixed(&["split"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The pieces of a text by the steps of a splitter, each as its bytes:
    /// [`split`].
    pieces = "split_pieces": Function2<Splitter, Text, List<List<Byte>>>
        => binary(|steps: Vec<SplitStep>, text: String| {
            split(&steps, &text).into_iter().map(|piece| text.as_bytes()[piece].to_vec()).collect::<Vec<_>>()
        }),
        checked with checks::texts;
}
