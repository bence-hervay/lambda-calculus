//! The steps a split is made of, and the split itself.

use std::ops::Range;

use lambda_term::option::named_option;

use super::{digits, gpt2, llama3};

/// One step of the pre-tokenizer of a released tokenizer, which cuts every
/// piece the steps before it made.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SplitStep {
    /// Every [digit](super::is_digit) on its own: Hugging Face's
    /// `Digits` with `individual_digits`.
    Digits,
    /// The pattern of GPT-2, with which Hugging Face's `ByteLevel` cuts
    /// text when `use_regex` is set; see
    /// [`CharacterClass`](super::CharacterClass) for its classes.
    Gpt2,
    /// The pattern of Llama 3, with which its family's tokenizers cut text
    /// in a `Split` before a `ByteLevel` that does not cut: digits in
    /// threes, contractions in either case, and line breaks kept with the
    /// white space before them.
    Llama3,
}

named_option! {
    SplitStep: "split step" {
        Digits => "digits",
        Gpt2 => "gpt2",
        Llama3 => "llama3",
    }
}

impl SplitStep {
    /// The pieces this step cuts `text` into, as ranges of bytes: in order,
    /// none empty, together the whole text.
    #[must_use]
    pub fn pieces(self, text: &str) -> Vec<Range<usize>> {
        match self {
            Self::Digits => digits::pieces(text),
            Self::Gpt2 => gpt2::pieces(text),
            Self::Llama3 => llama3::pieces(text),
        }
    }
}

/// The pieces of `text` after every step in turn, as ranges of bytes: in
/// order, none empty, together the whole text.
///
/// ```
/// use lambda_library::components::text::split::{SplitStep, split};
///
/// let text = "It's 2025:  done";
/// let pieces: Vec<&str> =
///     split(&[SplitStep::Digits, SplitStep::Gpt2], text).into_iter().map(|piece| &text[piece]).collect();
/// assert_eq!(pieces, ["It", "'s", " ", "2", "0", "2", "5", ":", " ", " done"]);
/// ```
#[must_use]
pub fn split(steps: &[SplitStep], text: &str) -> Vec<Range<usize>> {
    let mut pieces: Vec<Range<usize>> = Vec::new();
    if !text.is_empty() {
        pieces.push(0..text.len());
    }
    for step in steps {
        pieces = pieces
            .into_iter()
            .flat_map(|piece| {
                let offset = piece.start;
                step.pieces(&text[piece])
                    .into_iter()
                    .map(move |inner| inner.start + offset..inner.end + offset)
            })
            .collect();
    }
    pieces
}
