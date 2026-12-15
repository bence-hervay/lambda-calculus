//! What a pass writes after a prompt, alone: the tokens [`natively`]
//! picks, rolled and drawn as a run's loop rolls and draws, and their
//! text, decoded as a run that shows its text writes it after its prompt.
//! No term is made; a staged run of the same prompt, window and drawing
//! picks the same tokens and writes the same text.

use std::fmt;

use lambda_library::components::control::sample::SamplingTable;

use super::{Drawing, Pass, WindowOptions, natively};
use crate::model::TokenId;

/// The prompts of a file of prompts: its parts between the lines that are
/// only `---`, each without the line end before the next separator or
/// the end of the file. A part may be empty.
#[must_use]
pub fn read_prompts(text: &str) -> Vec<&str> {
    fn without_line_end(part: &str) -> &str {
        part.strip_suffix('\n').map_or(part, |line| line.strip_suffix('\r').unwrap_or(line))
    }
    let (mut prompts, mut start, mut at) = (Vec::new(), 0, 0);
    for line in text.split_inclusive('\n') {
        let end = at + line.len();
        if without_line_end(line) == "---" {
            prompts.push(without_line_end(&text[start..at]));
            start = end;
        }
        at = end;
    }
    prompts.push(without_line_end(&text[start..]));
    prompts
}

/// What a pass wrote after a prompt.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Continuation {
    /// The tokens it picked, the prompt's not among them.
    pub tokens: Vec<TokenId>,
    /// Their text, as a run that shows its text writes it after the
    /// prompt's.
    pub text: Vec<u8>,
}

/// Why a continuation was not written.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ContinuationError<P, D> {
    /// The pass failed at a position.
    Pass(P),
    /// The tokens it picked have no text.
    Decode(D),
}

impl<P: fmt::Display, D: fmt::Display> fmt::Display for ContinuationError<P, D> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pass(error) => write!(formatter, "the pass: {error}"),
            Self::Decode(error) => write!(formatter, "the text: {error}"),
        }
    }
}

impl<P: fmt::Debug + fmt::Display, D: fmt::Debug + fmt::Display> std::error::Error
    for ContinuationError<P, D>
{
}

/// What `pass` writes after `prompt` in the window of `options`, its
/// tokens picked as `drawing` says, their text made by `decode`: the
/// tokenizer's decoding of tokens that follow the prompt's.
///
/// # Errors
///
/// Fails where a position of the pass fails, or `decode` does.
///
/// # Panics
///
/// As [`natively`].
pub fn continuation<P: Pass, D>(
    pass: P,
    prompt: &[TokenId],
    options: WindowOptions,
    drawing: Drawing<&SamplingTable>,
    decode: impl FnOnce(&[TokenId]) -> Result<Vec<u8>, D>,
) -> Result<Continuation, ContinuationError<P::Error, D>> {
    let generated = natively(pass, prompt, options, drawing).map_err(ContinuationError::Pass)?;
    let text = decode(&generated.tokens).map_err(ContinuationError::Decode)?;
    Ok(Continuation { tokens: generated.tokens, text })
}
