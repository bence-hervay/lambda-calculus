//! `continuations`: what a model writes after each prompt of a file, from
//! its plain pass alone, rolled and drawn as the runs that show their text
//! roll and draw, so that each text is the one the lambda-calculus run of
//! the same prompt writes. No term is made.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example continuations -- \
//!     llama2c stories260K.bin tok512.bin prompts.txt --greedy --seeds 1-6
//! cargo run --release -p lambda-emulate --example continuations -- \
//!     llama SmolLM2-135M prompts.txt --greedy --seeds 1-6 --threads 8
//! cargo run --release -p lambda-emulate --example continuations -- \
//!     bitnet bitnet-b1.58-2B-4T prompts.txt --greedy --seeds 1-6 --threads 8
//! ```
//!
//! Each kind runs the pass its term runs run: `llama2c` the integer pass
//! at stories260K's widths, as `staged` does, its prompt framed as
//! llama2.c frames it; `llama` the integer pass at SmolLM2-135M's widths,
//! as `llama token` does; `bitnet` the binary64 pass of `bitnet window`.
//! The prompts are the parts of the file between lines that are only
//! `---`. Each is continued greedily with `--greedy`, and drawn from every
//! seed of `--seeds A-B` by the library's sampler at `--temperature T`
//! (0.8) with weights of `--power P` bits (15), for `--tokens N` tokens
//! (40) in a window of `--window W,K` positions (64,8). `--threads N` (1)
//! runs that many continuations at once. It prints every prompt with the
//! count of its tokens and every continuation's text, a line each, its
//! line ends written `\n`; then the seconds the passes took.

use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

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

/// What the command line asks for besides the model.
struct Request {
    prompts: String,
    choices: Vec<Option<u64>>,
    options: WindowOptions,
    temperature: f64,
    power: u32,
    threads: usize,
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = run(&arguments) {
        eprintln!("continuations: {error}");
        std::process::exit(1);
    }
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{path}: {error}"))
}

fn run(arguments: &[String]) -> Result<(), String> {
    let usage = "llama2c CHECKPOINT TOKENIZER PROMPTS | llama DIRECTORY PROMPTS | bitnet \
                 DIRECTORY PROMPTS, then [--greedy] [--seeds A-B] [--tokens N] [--window W,K] \
                 [--temperature T] [--power P] [--threads N]";
    let (kind, rest) = arguments.split_first().ok_or(usage)?;
    let files = if kind == "llama2c" { 3 } else { 2 };
    if rest.len() < files {
        return Err(usage.to_owned());
    }
    let (files, options) = rest.split_at(files);
    let request = request(files[files.len() - 1].as_str(), options)?;
    match kind.as_str() {
        "llama2c" => stories(&files[0], &files[1], &request),
        "llama" => smollm2(&files[0], &request),
        "bitnet" => bitnet(&files[0], &request),
        _ => Err(usage.to_owned()),
    }
}

fn request(prompts: &str, options: &[String]) -> Result<Request, String> {
    let mut request = Request {
        prompts: String::from_utf8(read(prompts)?).map_err(|_| format!("{prompts}: not UTF-8"))?,
        choices: Vec::new(),
        options: WindowOptions { count: 40, end: None, width: 64, keep: 8 },
        temperature: 0.8,
        power: 15,
        threads: 1,
    };
    let count = |value: &str| value.parse::<u64>().map_err(|_| format!("`{value}` is no count"));
    let mut options = options.iter();
    while let Some(option) = options.next() {
        if option == "--greedy" {
            request.choices.insert(0, None);
            continue;
        }
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--seeds" => {
                let (first, last) = value.split_once('-').unwrap_or((value, value));
                request.choices.extend((count(first)?..=count(last)?).map(Some));
            }
            "--tokens" => request.options.count = count(value)?,
            "--window" => {
                let (width, keep) =
                    value.split_once(',').ok_or_else(|| format!("`{value}` is not W,K"))?;
                (request.options.width, request.options.keep) = (count(width)?, count(keep)?);
                if request.options.keep == 0 || request.options.keep >= request.options.width {
                    return Err("a window keeps fewer tokens than it has positions".to_owned());
                }
            }
            "--temperature" => {
                request.temperature =
                    value.parse().map_err(|_| format!("`{value}` is no temperature"))?;
            }
            "--power" => {
                request.power = value.parse().map_err(|_| format!("`{value}` is no power"))?;
            }
            "--threads" => {
                request.threads = usize::try_from(count(value)?.max(1)).unwrap_or(1);
            }
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    if request.choices.is_empty() {
        return Err("nothing to write: --greedy or --seeds".to_owned());
    }
    Ok(request)
}

/// stories260K's integer pass, its prompts framed as llama2.c frames them.
fn stories(checkpoint: &str, tokenizer: &str, request: &Request) -> Result<(), String> {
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
    write_all(
        "the integer pass at stories260K's widths",
        &prompts,
        request,
        logits,
        &|| IntegerPass::new(&integer),
        &decode,
    )
}

/// `SmolLM2`'s integer pass at the widths `llama token` quantises it with.
fn smollm2(directory: &str, request: &Request) -> Result<(), String> {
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
    write_all(
        "the integer pass at SmolLM2-135M's widths",
        &prompts,
        request,
        logits,
        &|| IntegerPass::new(&integer),
        &decode,
    )
}

/// `BitNet`'s pass in binary64.
fn bitnet(directory: &str, request: &Request) -> Result<(), String> {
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
    write_all(
        "the binary64 pass",
        &prompts,
        request,
        logits,
        &|| BitNetPass::<f64>::new(&model, logits),
        &decode,
    )
}

fn read_pipeline(directory: &str) -> Result<Pipeline, String> {
    let file = read_tokenizer_file(&read(&format!("{directory}/tokenizer.json"))?)
        .map_err(|error| format!("{directory}/tokenizer.json: {error}"))?;
    pipeline(&file).map_err(|error| format!("{directory}/tokenizer.json: {error}"))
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
