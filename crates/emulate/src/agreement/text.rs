//! Text a float model writes itself, to measure other forms of it on.

use crate::float::{FloatForward, ForwardError};
use crate::llama2c::BEGINNING;
use crate::model::{FloatModel, TokenId};
use crate::sampling::{Choice, Sampler};

/// Sequences written by `model` until they hold `tokens` tokens in all:
/// each starts with [`BEGINNING`] and runs until the model writes it
/// again or the context is full, drawn by `choice` from a generator
/// seeded with `seed`.
///
/// # Errors
///
/// Fails if the model cannot take [`BEGINNING`] as a token.
pub fn written_sequences(
    model: &FloatModel,
    tokens: usize,
    choice: Choice,
    seed: u64,
) -> Result<Vec<Vec<TokenId>>, ForwardError> {
    let mut sampler = Sampler::new(choice, seed);
    let mut forward = FloatForward::new(model);
    let mut sequences = Vec::new();
    let mut written = 0;
    while written < tokens {
        forward.reset();
        let mut sequence = vec![BEGINNING];
        while sequence.len() < model.shape().context() {
            let last = *sequence.last().unwrap_or(&BEGINNING);
            let next = sampler.choose(forward.step(last)?);
            if next == BEGINNING {
                break;
            }
            sequence.push(next);
        }
        written += sequence.len();
        sequences.push(sequence);
    }
    Ok(sequences)
}
