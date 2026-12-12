//! Runs a llama2.c model in `f32` from its checkpoint and tokenizer, and
//! compares files of logits with a reference implementation's.
//!
//! Generate as llama2.c's `run` does, from the beginning token and the
//! prompt, until the beginning token comes again or `--steps` positions
//! are computed (the context, unless given), and write every position's
//! logits if `--logits` says where:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example llama2c -- generate \
//!     stories260K.bin tok512.bin --steps 256 --logits ours.lgts
//! ```
//!
//! Without `--temperature` the greatest score is taken; with it, a token
//! is drawn at that temperature from a generator seeded by `--seed`.
//!
//! Compare two files of logits:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example llama2c -- compare reference.lgts ours.lgts
//! ```

use std::process::ExitCode;

use lambda_emulate::llama2c::{read_checkpoint, read_tokenizer};
use lambda_emulate::tokenizer::{BEGINNING, EncodeOptions, decode, encode};
use lambda_emulate::validation::{LogitsFile, LogitsRecord, compare, read_logits, write_logits};
use lambda_emulate::{Choice, FloatForward, Sampler, Token};

/// What generating needs.
struct Generate {
    checkpoint: String,
    tokenizer: String,
    steps: Option<usize>,
    prompt: String,
    choice: Choice,
    seed: u64,
    logits: Option<String>,
}

/// Reads `generate CHECKPOINT TOKENIZER [OPTIONS]`.
fn generate_request(arguments: &[String]) -> Result<Generate, String> {
    let [checkpoint, tokenizer, options @ ..] = arguments else {
        return Err("generate CHECKPOINT TOKENIZER [--steps N] [--prompt TEXT] [--temperature T] \
                    [--seed S] [--logits FILE]"
            .to_owned());
    };
    let mut request = Generate {
        checkpoint: checkpoint.clone(),
        tokenizer: tokenizer.clone(),
        steps: None,
        prompt: String::new(),
        choice: Choice::Greedy,
        seed: 0,
        logits: None,
    };
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        let number = |what: &str| format!("`{option}` is {what}, not `{value}`");
        match option.as_str() {
            "--steps" => request.steps = Some(value.parse().map_err(|_| number("a count"))?),
            "--prompt" => request.prompt.clone_from(value),
            "--temperature" => {
                request.choice =
                    Choice::Temperature(value.parse().map_err(|_| number("a number"))?);
            }
            "--seed" => request.seed = value.parse().map_err(|_| number("a number"))?,
            "--logits" => request.logits = Some(value.clone()),
            _ => return Err(format!("`{option}` is not an option of generate")),
        }
    }
    Ok(request)
}

/// Generates and prints the text.
fn generate(request: &Generate) -> Result<(), String> {
    let read = |path: &str| std::fs::read(path).map_err(|error| format!("{path}: {error}"));
    let checkpoint = read_checkpoint(&read(&request.checkpoint)?)
        .map_err(|error| format!("{}: {error}", request.checkpoint))?;
    let model = checkpoint.model;
    let vocabulary = read_tokenizer(&read(&request.tokenizer)?, model.shape().vocabulary())
        .map_err(|error| format!("{}: {error}", request.tokenizer))?;
    let prompt = encode(&vocabulary, &request.prompt, EncodeOptions::PROMPT)
        .map_err(|error| error.to_string())?;
    let steps = request.steps.unwrap_or(usize::MAX).min(model.shape().context());
    let mut forward = FloatForward::new(&model);
    let mut sampler = Sampler::new(request.choice, request.seed);
    let mut records = Vec::new();
    let mut text = Vec::new();
    let mut token = prompt[0];
    for position in 0..steps {
        let at = forward.position();
        let logits = forward.step(token).map_err(|error| error.to_string())?;
        if request.logits.is_some() {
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
    if let Some(path) = &request.logits {
        let file = LogitsFile { vocabulary: model.shape().vocabulary(), records };
        let mut bytes = Vec::new();
        write_logits(&file, &mut bytes).map_err(|error| error.to_string())?;
        std::fs::write(path, bytes).map_err(|error| format!("{path}: {error}"))?;
        eprintln!("{} positions written to {path}", file.records.len());
    }
    Ok(())
}

/// Compares two files of logits and says how far they agree.
fn compare_files(arguments: &[String]) -> Result<(), String> {
    let [reference, candidate] = arguments else {
        return Err("compare REFERENCE CANDIDATE".to_owned());
    };
    let read = |path: &String| -> Result<LogitsFile, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
        read_logits(&bytes).map_err(|error| format!("{path}: {error}"))
    };
    let (reference, candidate) = (read(reference)?, read(candidate)?);
    let comparison = compare(&reference, &candidate).map_err(|error| error.to_string())?;
    println!("{comparison}");
    let tokens =
        |file: &LogitsFile| file.records.iter().map(|record| record.token).collect::<Vec<Token>>();
    println!("fed tokens identical: {}", tokens(&reference) == tokens(&candidate));
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let outcome = match arguments.split_first() {
        Some((command, rest)) if command == "generate" => {
            generate_request(rest).and_then(|request| generate(&request))
        }
        Some((command, rest)) if command == "compare" => compare_files(rest),
        _ => Err("a command: generate or compare".to_owned()),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("llama2c: {message}");
            ExitCode::FAILURE
        }
    }
}
