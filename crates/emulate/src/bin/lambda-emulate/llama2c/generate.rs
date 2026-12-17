//! `llama2c generate`: a llama2.c model run in `f32` from its checkpoint
//! and tokenizer, as llama2.c's `run` runs it, with every position's
//! logits written to a file if asked.

use std::path::PathBuf;

use clap::Args;
use lambda_emulate::llama2c::{BEGINNING, EncodeOptions, decode, encode};
use lambda_emulate::validation::{LogitsFile, LogitsRecord, write_logits};
use lambda_emulate::{Choice, FloatForward, Mathematics, Sampler};

use super::reading::{read_model, read_vocabulary};
use crate::failure::{Failure, file_failed};

/// Generate as llama2.c's `run` does, and write every position's logits
///
/// From the beginning token and the prompt, until the beginning token
/// comes again or `--steps` positions are computed (the context, unless
/// given). Without `--temperature` the greatest score is taken; with it, a
/// token is drawn at that temperature from a generator seeded by `--seed`.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: models/stories260K/stories260K.bin and models/stories260K/tok512.bin (docs/models.md).\n\
                        Example: lambda-emulate llama2c generate models/stories260K/stories260K.bin \
                        models/stories260K/tok512.bin --steps 256 --logits ours.lgts"
)]
pub struct Generate {
    /// The model's checkpoint, llama2.c's legacy `f32` format
    checkpoint: PathBuf,
    /// The model's tokenizer, llama2.c's format
    tokenizer: PathBuf,
    /// The most positions to compute; the context by default
    #[arg(long)]
    steps: Option<usize>,
    /// The prompt
    #[arg(long, default_value = "")]
    prompt: String,
    /// Draw tokens at this temperature instead of taking the greatest score
    #[arg(long)]
    temperature: Option<f64>,
    /// The seed of the generator the tokens are drawn from
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Write every position's logits to this file, in the `LGTS` format
    #[arg(long)]
    logits: Option<PathBuf>,
    /// How the pass computes the exponential, the square root and the
    /// rotary angles
    #[arg(long, default_value_t = Mathematics::Host)]
    mathematics: Mathematics,
}

impl Generate {
    /// Generates and prints the text.
    pub fn run(&self) -> Result<(), Failure> {
        let model = read_model(&self.checkpoint)?;
        let vocabulary = read_vocabulary(&self.tokenizer, model.shape().vocabulary())?;
        let prompt = encode(&vocabulary, self.prompt.as_bytes(), EncodeOptions::PROMPT);
        let steps = self.steps.unwrap_or(usize::MAX).min(model.shape().context());
        let choice = self.temperature.map_or(Choice::Greedy, Choice::Temperature);
        let mut forward = FloatForward::new_with(&model, self.mathematics);
        let mut sampler = Sampler::new(choice, self.seed);
        let mut records = Vec::new();
        let mut text = Vec::new();
        let mut token = prompt[0];
        for position in 0..steps {
            let at = forward.position();
            let logits = forward.step(token).map_err(|error| error.to_string())?;
            if self.logits.is_some() {
                records.push(LogitsRecord { token, position: at, logits: logits.to_vec() });
            }
            let next = match prompt.get(position + 1) {
                Some(&forced) => forced,
                None => sampler.choose(logits),
            };
            if next == BEGINNING {
                break;
            }
            decode(&vocabulary, token, next, &mut text).map_err(|error| error.to_string())?;
            token = next;
        }
        println!("{}", String::from_utf8_lossy(&text));
        if let Some(path) = &self.logits {
            let file = LogitsFile { vocabulary: model.shape().vocabulary(), records };
            let mut bytes = Vec::new();
            write_logits(&file, &mut bytes).map_err(|error| error.to_string())?;
            std::fs::write(path, bytes)
                .map_err(|error| file_failed!("{}: {error}", path.display()))?;
            eprintln!("{} positions written to {}", file.records.len(), path.display());
        }
        Ok(())
    }
}
