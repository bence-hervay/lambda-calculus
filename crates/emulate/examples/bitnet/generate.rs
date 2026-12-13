//! `generate`: a prompt's text through the library's tokenizer, then the
//! pass's best token at each position, written as text.

use std::io::Write;
use std::time::Instant;

use lambda_emulate::TokenId;
use lambda_emulate::bitnet::{BitNetForward, BitNetModel, Float};
use lambda_library::components::text::pipeline::Pipeline;

use crate::compare::best;
use crate::format::Format;
use crate::reading::{encode, read_config, read_pipeline, read_prompt, with_model};

struct Options {
    prompt: Option<Vec<TokenId>>,
    format: Format,
    tokens: usize,
}

fn options(arguments: &[String], pipeline: &Pipeline) -> Result<Options, String> {
    let mut options = Options { prompt: None, format: Format::Binary64, tokens: 16 };
    let mut arguments = arguments.iter();
    while let Some(option) = arguments.next() {
        let value = arguments.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--prompt" => options.prompt = Some(encode(pipeline, value)?),
            "--case" => options.prompt = Some(read_prompt(value, pipeline)?),
            "--format" => options.format = Format::parse(value)?,
            "--tokens" => {
                options.tokens = value.parse().map_err(|_| format!("`{value}` is no count"))?;
            }
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    Ok(options)
}

/// Text as it comes a token at a time: the bytes of a character that a
/// token begins and a later one ends are held until it is whole.
struct Text {
    pending: Vec<u8>,
}

impl Text {
    /// Writes what `bytes` complete, and holds a character left open.
    fn write(&mut self, bytes: &[u8]) -> Result<(), String> {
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
    fn finish(&mut self) -> Result<(), String> {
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
) -> Result<usize, String> {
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
        token = TokenId::new(u32::try_from(best(&scores)).map_err(|error| error.to_string())?);
        if ends.contains(&token) {
            text.finish()?;
            return Ok(prompt.len() + generated);
        }
        text.write(&decode(token)?)?;
    }
    text.finish()?;
    Ok(prompt.len() + tokens - 1)
}

pub fn generate(directory: &str, arguments: &[String]) -> Result<(), String> {
    let pipeline = read_pipeline(directory)?;
    let options = options(arguments, &pipeline)?;
    let prompt = options.prompt.ok_or("no prompt: --prompt TEXT or --case DIRECTORY")?;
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
