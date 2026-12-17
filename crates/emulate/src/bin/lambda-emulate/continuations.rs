//! `<format> continuations`: what a model writes after each prompt of a file, from
//! its plain pass alone, rolled and drawn as the runs that show their text
//! roll and draw, so that each text is the one the lambda-calculus run of
//! the same prompt writes. No term is made.

use std::fmt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use clap::Args;
use lambda_emulate::bitnet::BitNetModel;
use lambda_emulate::huggingface::bitnet::{self, BitNetTensors};
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::huggingface::{Checkpoint, LlamaTensors, pipeline, read_config};
use lambda_emulate::integer::{IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{EncodeOptions, decode_all, encode, read_checkpoint, read_tokenizer};
use lambda_emulate::run::window::{
    BitNetPass, Drawing, IntegerPass, Pass, WindowOptions, continuation, read_prompts,
};
use lambda_emulate::{TokenId, llama2c, safetensors};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::text::pipeline::Pipeline;
use lambda_library::components::text::token::{Vocabulary, specification};

use crate::failure::{Failure, refused};
use crate::files;
use crate::values;

/// What the integer pass of a llama2.c model at stories260K's widths
/// writes after each prompt of a file
///
/// The pass `llama2c staged` runs, its prompt framed as llama2.c frames
/// it, rolled and drawn as the runs that show their text roll and draw,
/// so that each text is the one its run as terms writes; no term is made.
/// The prompts are the parts of the file between lines that are only
/// `---`. Prints every prompt with the count of its tokens and every
/// continuation's text, a line each, its line ends written `\n`; then the
/// seconds the passes took.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: models/stories260K/stories260K.bin and models/stories260K/tok512.bin (docs/models.md), and a file of prompts.\n\
                        Example: lambda-emulate llama2c continuations models/stories260K/stories260K.bin \
                        models/stories260K/tok512.bin prompts.txt --greedy --seeds 1-6"
)]
pub struct Llama2c {
    /// The model's checkpoint, llama2.c's legacy `f32` format
    checkpoint: String,
    /// The model's tokenizer, llama2.c's format
    tokenizer: String,
    /// The file of prompts
    prompts: String,
    #[command(flatten)]
    settings: Settings,
}

/// What the integer pass of `SmolLM2`-135M at its widths writes after each
/// prompt of a file
///
/// The pass `llama token` runs,
/// rolled and drawn as the runs that show their text roll and draw, so
/// that each text is the one its run as terms writes; no term is made. The
/// prompts are the parts of the file between lines that are only `---`.
/// Prints every prompt with the count of its tokens and every
/// continuation's text, a line each, its line ends written `\n`; then the
/// seconds the passes took.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a Llama's directory with one model.safetensors (docs/models.md), and a file of prompts.\n\
                        Example: lambda-emulate llama continuations models/SmolLM2-135M prompts.txt \
                        --greedy --seeds 1-6 --threads 8"
)]
pub struct Llama {
    /// The model's directory
    directory: String,
    /// The file of prompts
    prompts: String,
    #[command(flatten)]
    settings: Settings,
}

/// What the binary64 pass of a `BitNet` writes after each prompt of a file
///
/// The pass `bitnet window` runs,
/// rolled and drawn as the runs that show their text roll and draw, so
/// that each text is the one its run as terms writes; no term is made. The
/// prompts are the parts of the file between lines that are only `---`.
/// Prints every prompt with the count of its tokens and every
/// continuation's text, a line each, its line ends written `\n`; then the
/// seconds the passes took.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a BitNet's directory with one model.safetensors (docs/models.md), and a file of prompts.\n\
                        Example: lambda-emulate bitnet continuations models/bitnet-b1.58-2B-4T prompts.txt \
                        --greedy --seeds 1-6 --threads 8"
)]
pub struct Bitnet {
    /// The model's directory
    directory: String,
    /// The file of prompts
    prompts: String,
    #[command(flatten)]
    settings: Settings,
}

/// How every prompt is continued.
#[derive(Args, Debug)]
pub struct Settings {
    /// Continue every prompt greedily
    #[arg(long, required_unless_present = "seeds")]
    greedy: bool,
    /// Draw a continuation of every prompt from each seed of `A-B`, or of
    /// `A` alone
    #[arg(long, value_parser = seeds)]
    seeds: Option<(u64, u64)>,
    /// How many tokens a continuation has
    #[arg(long, default_value_t = 40)]
    tokens: u64,
    /// A window of `W` positions that keeps `K` tokens when it rolls, `W,K`
    #[arg(long, value_parser = values::window, default_value = "64,8")]
    window: (u64, u64),
    /// The temperature of the library's sampler
    #[arg(long, default_value_t = 0.8)]
    temperature: f64,
    /// The bits of the sampler's table of weights
    #[arg(long, default_value_t = 15)]
    power: u32,
    /// How many continuations are written at once
    #[arg(long, default_value_t = 1)]
    threads: u64,
}

/// The seeds `A-B`, or `A` alone.
fn seeds(text: &str) -> Result<(u64, u64), String> {
    let (first, last) = text.split_once('-').unwrap_or((text, text));
    let count = |value: &str| value.parse().map_err(|_| format!("`{value}` is no seed"));
    Ok((count(first)?, count(last)?))
}

impl Llama2c {
    /// Writes every continuation.
    pub fn run(&self) -> Result<(), Failure> {
        stories(&self.checkpoint, &self.tokenizer, &request(&self.prompts, &self.settings)?)
    }
}

impl Llama {
    /// Writes every continuation.
    pub fn run(&self) -> Result<(), Failure> {
        smollm2(&self.directory, &request(&self.prompts, &self.settings)?)
    }
}

impl Bitnet {
    /// Writes every continuation.
    pub fn run(&self) -> Result<(), Failure> {
        bitnet(&self.directory, &request(&self.prompts, &self.settings)?)
    }
}

/// What the command line asks for besides the model.
struct Request {
    prompts: String,
    choices: Vec<Option<u64>>,
    options: WindowOptions,
    temperature: f64,
    power: u32,
    threads: usize,
}

fn read(path: &str) -> Result<Vec<u8>, Failure> {
    files::read(Path::new(path))
}

fn request(prompts: &str, settings: &Settings) -> Result<Request, Failure> {
    let (width, keep) = settings.window;
    if keep == 0 || keep >= width {
        return Err(Failure::from("a window keeps fewer tokens than it has positions"));
    }
    let mut choices = Vec::new();
    if settings.greedy {
        choices.push(None);
    }
    if let Some((first, last)) = settings.seeds {
        choices.extend((first..=last).map(Some));
    }
    if choices.is_empty() {
        return Err(Failure::from("nothing to write: --greedy or --seeds"));
    }
    Ok(Request {
        prompts: String::from_utf8(read(prompts)?).map_err(|_| refused!("{prompts}: not UTF-8"))?,
        choices,
        options: WindowOptions { count: settings.tokens, end: None, width, keep },
        temperature: settings.temperature,
        power: settings.power,
        threads: usize::try_from(settings.threads.max(1)).unwrap_or(1),
    })
}

/// stories260K's integer pass, its prompts framed as llama2.c frames them.
fn stories(checkpoint: &str, tokenizer: &str, request: &Request) -> Result<(), Failure> {
    let model = read_checkpoint(&read(checkpoint)?).map_err(|error| error.to_string())?.model;
    let pieces = read_tokenizer(&read(tokenizer)?, model.shape().vocabulary())
        .map_err(|error| error.to_string())?;
    let vocabulary = llama2c::vocabulary(&pieces).map_err(|error| error.to_string())?;
    let integer = IntegerModel::quantise(&model, QuantiseOptions::STORIES_260K)
        .map_err(|error| error.to_string())?;
    let logits = integer.options().logits.0;
    let prompts: Vec<(String, Vec<TokenId>)> = read_prompts(&request.prompts)
        .into_iter()
        .map(|text| (text.to_owned(), encode(&vocabulary, text.as_bytes(), EncodeOptions::PROMPT)))
        .collect();
    let decode = |prompt: &[TokenId], tokens: &[TokenId]| {
        decode_all(&vocabulary, prompt.last().copied(), tokens).map_err(|error| error.to_string())
    };
    Ok(write_all(
        "the integer pass at stories260K's widths",
        &prompts,
        request,
        logits,
        &|| IntegerPass::new(&integer),
        &decode,
    )?)
}

/// `SmolLM2`'s integer pass at the widths `llama token` quantises it with.
fn smollm2(directory: &str, request: &Request) -> Result<(), Failure> {
    let config = read_config(&read(&format!("{directory}/config.json"))?)
        .map_err(|error| error.to_string())?;
    let bytes = read(&format!("{directory}/model.safetensors"))?;
    let file = safetensors::read(&bytes).map_err(|error| error.to_string())?;
    let tensors = LlamaTensors::new(&config, &Checkpoint::single(&file))
        .map_err(|error| error.to_string())?;
    let model = tensors.float_model(&config).map_err(|error| error.to_string())?;
    let integer = IntegerModel::quantise(&model, QuantiseOptions::SMOLLM2_135M)
        .map_err(|error| error.to_string())?;
    drop(model);
    let pipeline = read_pipeline(directory)?;
    let logits = integer.options().logits.0;
    let prompts = pipeline_prompts(&pipeline, request)?;
    let decode = decoder(&pipeline);
    Ok(write_all(
        "the integer pass at SmolLM2-135M's widths",
        &prompts,
        request,
        logits,
        &|| IntegerPass::new(&integer),
        &decode,
    )?)
}

/// `BitNet`'s pass in binary64.
fn bitnet(directory: &str, request: &Request) -> Result<(), Failure> {
    let config = bitnet::read_config(&read(&format!("{directory}/config.json"))?)
        .map_err(|error| error.to_string())?;
    let bytes = read(&format!("{directory}/model.safetensors"))?;
    let file = safetensors::read(&bytes).map_err(|error| error.to_string())?;
    let checkpoint = Checkpoint::single(&file);
    let tensors = BitNetTensors::new(&config, &checkpoint).map_err(|error| error.to_string())?;
    let model = BitNetModel::new(&config, &tensors).map_err(|error| error.to_string())?;
    let pipeline = read_pipeline(directory)?;
    let logits = TableOptions::DEFAULT.logits;
    let prompts = pipeline_prompts(&pipeline, request)?;
    let decode = decoder(&pipeline);
    Ok(write_all(
        "the binary64 pass",
        &prompts,
        request,
        logits,
        &|| BitNetPass::<f64>::new(&model, logits),
        &decode,
    )?)
}

fn read_pipeline(directory: &str) -> Result<Pipeline, Failure> {
    let file = read_tokenizer_file(&read(&format!("{directory}/tokenizer.json"))?)
        .map_err(|error| format!("{directory}/tokenizer.json: {error}"))?;
    Ok(pipeline(&file).map_err(|error| format!("{directory}/tokenizer.json: {error}"))?)
}

/// The decoding of `pipeline`, as `Pipeline::decode` decodes, over its
/// vocabulary alone, which threads can share.
fn decoder(
    pipeline: &Pipeline,
) -> impl Fn(&[TokenId], &[TokenId]) -> Result<Vec<u8>, String> + Sync + '_ {
    let vocabulary: &Vocabulary = pipeline.vocabulary();
    move |_, tokens| specification::decode(vocabulary, tokens).map_err(|error| error.to_string())
}

fn pipeline_prompts(
    pipeline: &Pipeline,
    request: &Request,
) -> Result<Vec<(String, Vec<TokenId>)>, String> {
    read_prompts(&request.prompts)
        .into_iter()
        .map(|text| match pipeline.encode(text) {
            tokens if tokens.is_empty() => Err(format!("`{text}` has no tokens")),
            tokens => Ok((text.to_owned(), tokens)),
        })
        .collect()
}

/// The text of a prompt's tokens and the tokens after them.
type Decode<'a> = dyn Fn(&[TokenId], &[TokenId]) -> Result<Vec<u8>, String> + Sync + 'a;

/// One continuation: its text, or why there is none, and the seconds its
/// pass took.
type Written = (Result<Vec<u8>, String>, f64);

/// Writes every continuation of every prompt, `request.threads` at once,
/// each pass made by `pass` and its text by `decode`; then prints them in
/// order.
fn write_all<P: Pass>(
    what: &str,
    prompts: &[(String, Vec<TokenId>)],
    request: &Request,
    logits: u32,
    pass: &(dyn Fn() -> P + Sync),
    decode: &Decode<'_>,
) -> Result<(), String>
where
    P::Error: fmt::Display,
{
    let options = TableOptions { temperature: request.temperature, logits, power: request.power };
    let table = SamplingTable::exponential(options, LengthLimit::DEFAULT)
        .map_err(|error| error.to_string())?;
    let jobs: Vec<(usize, Option<u64>)> = (0..prompts.len())
        .flat_map(|prompt| request.choices.iter().map(move |&choice| (prompt, choice)))
        .collect();
    let next = AtomicUsize::new(0);
    let written: Mutex<Vec<Option<Written>>> = Mutex::new(vec![None; jobs.len()]);
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..request.threads.min(jobs.len()) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(prompt, choice)) = jobs.get(index) else { break };
                    let tokens = &prompts[prompt].1;
                    let drawing = match choice {
                        None => Drawing::Greatest,
                        Some(seed) => Drawing::Drawn { table: &table, seed },
                    };
                    let begun = Instant::now();
                    let text = continuation(pass(), tokens, request.options, drawing, |picked| {
                        decode(tokens, picked)
                    })
                    .map(|continued| continued.text)
                    .map_err(|error| error.to_string());
                    let seconds = begun.elapsed().as_secs_f64();
                    written.lock().expect("no thread panicked")[index] = Some((text, seconds));
                }
            });
        }
    });
    let wall = started.elapsed().as_secs_f64();
    let written = written.into_inner().expect("no thread panicked");
    let WindowOptions { count, width, keep, .. } = request.options;
    println!(
        "{what}; {count} tokens after each prompt in a window of {width} keeping {keep}; drawn at \
         temperature {} with weights of {} bits",
        request.temperature, request.power
    );
    let mut passes = 0.0;
    for ((prompt, choice), done) in jobs.iter().zip(&written) {
        let (text, tokens) = &prompts[*prompt];
        if request.choices.first() == Some(choice) {
            println!(
                "\nprompt {} ({} tokens): {}",
                prompt + 1,
                tokens.len(),
                one_line(text.as_bytes())
            );
        }
        let (continued, seconds) = done.as_ref().ok_or("a continuation was not written")?;
        passes += seconds;
        let name = choice.map_or_else(|| "greedy".to_owned(), |seed| format!("seed {seed}"));
        match continued {
            Ok(text) => println!("  {name}: {}", one_line(text)),
            Err(error) => println!("  {name}: failed: {error}"),
        }
    }
    println!(
        "\n{} continuations in {wall:.1} s on {} threads; the passes took {passes:.1} s in all",
        jobs.len(),
        request.threads.min(jobs.len())
    );
    Ok(())
}

/// `text` on one line: its line ends, tabs and backslashes written as
/// escapes, every other character as it is.
fn one_line(text: &[u8]) -> String {
    let mut line = String::new();
    for character in String::from_utf8_lossy(text).chars() {
        match character {
            '\\' => line.push_str("\\\\"),
            '\n' => line.push_str("\\n"),
            '\r' => line.push_str("\\r"),
            '\t' => line.push_str("\\t"),
            other if other.is_control() => line.extend(other.escape_unicode()),
            other => line.push(other),
        }
    }
    line
}
