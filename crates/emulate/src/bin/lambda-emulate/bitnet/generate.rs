//! `bitnet generate`: a prompt's text through the library's tokenizer, then the
//! pass's best token at each position, written as text.

use std::io::Write;
use std::time::Instant;

use clap::Args;
use lambda_emulate::TokenId;
use lambda_emulate::bitnet::{BitNetForward, BitNetModel, Float};
use lambda_emulate::sampling::first_greatest;
use lambda_library::components::text::pipeline::Pipeline;

use super::format::Format;
use super::reading::{encode, read_config, read_pipeline, read_prompt, with_model};
use crate::failure::Failure;

/// Generate greedily from a prompt with a `BitNet`'s pass
///
/// Feeds the tokens of the prompt, made tokens by the library's tokenizer
/// converted from the model's `tokenizer.json`, to the pass, then each
/// best token, the first of the greatest scores, until `--tokens` of them
/// or one that ends a text by the configuration, and writes the prompt and
/// what follows it as text.
#[derive(Args, Debug)]
#[command(after_help = "Needs: a BitNet's directory (docs/models.md).\n\
                        Example: lambda-emulate bitnet generate models/bitnet-b1.58-2B-4T \
                        --prompt 'The capital of France is' --tokens 16")]
pub struct Generate {
    /// The model's directory
    directory: String,
    /// The prompt
    #[arg(long, required_unless_present = "case", conflicts_with = "case")]
    prompt: Option<String>,
    /// A reference's case, whose `prompt.txt` gives the prompt
    #[arg(long)]
    case: Option<String>,
    /// The format the pass runs in
    #[arg(long, default_value_t = Format::Binary64)]
    format: Format,
    /// How many tokens to generate
    #[arg(long, default_value_t = 16)]
    tokens: usize,
}

/// Text as it comes a token at a time: the bytes of a character that a
/// token begins and a later one ends are held until it is whole.
struct Text {
    pending: Vec<u8>,
}

impl Text {
    /// Writes what `bytes` complete, and holds a character left open.
    fn write(&mut self, bytes: &[u8]) -> Result<(), Failure> {
        self.pending.extend_from_slice(bytes);
        let whole = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => self.pending.len(),
        };
        let mut output = std::io::stdout().lock();
        let text = String::from_utf8_lossy(&self.pending[..whole]);
        write!(output, "{text}")
            .and_then(|()| output.flush())
            .map_err(|error| error.to_string())?;
        self.pending.drain(..whole);
        Ok(())
    }

    /// Writes what is held, whole or not.
    fn finish(&mut self) -> Result<(), Failure> {
        let mut output = std::io::stdout().lock();
        let text = String::from_utf8_lossy(&self.pending);
        writeln!(output, "{text}").map_err(|error| error.to_string())?;
        self.pending.clear();
        Ok(())
    }
}

/// Feeds `prompt` and then each best token, `tokens` of them or until one
/// of `ends`, writing the text of each; the positions run.
fn run<F: Float>(
    model: &BitNetModel<'_>,
    pipeline: &Pipeline,
    prompt: &[TokenId],
    tokens: usize,
    ends: &[TokenId],
) -> Result<usize, Failure> {
    let mut forward = BitNetForward::<F>::new(model);
    let mut text = Text { pending: Vec::new() };
    let decode = |token: TokenId| pipeline.decode(&[token]).map_err(|error| error.to_string());
    let (&last, before) = prompt.split_last().ok_or("no prompt")?;
    for &token in before {
        forward.step(token).map_err(|error| error.to_string())?;
    }
    let mut token = last;
    for generated in 0..tokens {
        let scores: Vec<f64> = forward
            .step(token)
            .map_err(|error| error.to_string())?
            .iter()
            .map(|x| x.to_f64())
            .collect();
        token = TokenId::new(
            u32::try_from(first_greatest(&scores)).map_err(|error| error.to_string())?,
        );
        if ends.contains(&token) {
            text.finish()?;
            return Ok(prompt.len() + generated);
        }
        text.write(&decode(token)?)?;
    }
    text.finish()?;
    Ok(prompt.len() + tokens - 1)
}

impl Generate {
    /// Writes the prompt and what the pass generates after it.
    pub fn run(&self) -> Result<(), Failure> {
        let (directory, options) = (self.directory.as_str(), self);
        let pipeline = read_pipeline(directory)?;
        let prompt = match (&self.prompt, &self.case) {
            (Some(text), _) => encode(&pipeline, text)?,
            (None, Some(case)) => read_prompt(case, &pipeline)?,
            (None, None) => {
                return Err(Failure::from("no prompt: --prompt TEXT or --case DIRECTORY"));
            }
        };
        let ends = read_config(directory)?.ends;
        with_model(directory, |model| {
            let shown = pipeline.decode(&prompt).map_err(|error| error.to_string())?;
            print!("{}", String::from_utf8_lossy(&shown));
            let started = Instant::now();
            let positions = match options.format {
                Format::Binary64 => run::<f64>(model, &pipeline, &prompt, options.tokens, &ends)?,
                Format::Binary32 => run::<f32>(model, &pipeline, &prompt, options.tokens, &ends)?,
            };
            let seconds = started.elapsed().as_secs_f64();
            eprintln!(
                "{positions} positions of the {} pass, {} of them the prompt's, in {seconds:.1} s, {:.3} s a position",
                options.format.name(),
                prompt.len(),
                seconds / positions.max(1) as f64
            );
            Ok(())
        })
    }
}
