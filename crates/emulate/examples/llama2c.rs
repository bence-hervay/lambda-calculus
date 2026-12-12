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
//! Encode every line of a file as a prompt, as llama2.c does, and print
//! the tokens of each line on a line:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example llama2c -- encode tok512.bin 512 lines.txt
//! ```
//!
//! Compare two files of logits:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example llama2c -- compare reference.lgts ours.lgts
//! ```

use std::process::ExitCode;

use lambda_emulate::llama2c::{
    BEGINNING, EncodeOptions, decode, encode, read_checkpoint, read_tokenizer, vocabulary,
};
use lambda_emulate::validation::{LogitsFile, LogitsRecord, compare, read_logits, write_logits};
use lambda_emulate::{Choice, FloatForward, Mathematics, Sampler, TokenId};

/// What generating needs.
struct Generate {
    checkpoint: String,
    tokenizer: String,
    steps: Option<usize>,
    prompt: String,
    choice: Choice,
    seed: u64,
    logits: Option<String>,
    mathematics: Mathematics,
}

/// Reads `generate CHECKPOINT TOKENIZER [OPTIONS]`.
fn generate_request(arguments: &[String]) -> Result<Generate, String> {
    let [checkpoint, tokenizer, options @ ..] = arguments else {
        return Err("generate CHECKPOINT TOKENIZER [--steps N] [--prompt TEXT] [--temperature T] \
                    [--seed S] [--logits FILE] [--mathematics host|double|defined]"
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
        mathematics: Mathematics::Host,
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
            "--mathematics" => {
                request.mathematics = value.parse().map_err(|error| format!("{error}"))?;
            }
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
    let pieces = read_tokenizer(&read(&request.tokenizer)?, model.shape().vocabulary())
        .map_err(|error| format!("{}: {error}", request.tokenizer))?;
    let vocabulary =
        vocabulary(&pieces).map_err(|error| format!("{}: {error}", request.tokenizer))?;
    let prompt = encode(&vocabulary, request.prompt.as_bytes(), EncodeOptions::PROMPT);
    let steps = request.steps.unwrap_or(usize::MAX).min(model.shape().context());
    let mut forward = FloatForward::new_with(&model, request.mathematics);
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

/// Encodes every line of a file as a prompt, as llama2.c does, and prints
/// the tokens of each on a line of their own.
fn encode_lines(arguments: &[String]) -> Result<(), String> {
    let [tokenizer, tokens, lines] = arguments else {
        return Err("encode TOKENIZER TOKENS LINES".to_owned());
    };
    let read = |path: &String| std::fs::read(path).map_err(|error| format!("{path}: {error}"));
    let tokens = tokens.parse().map_err(|_| format!("`{tokens}` is not a count of tokens"))?;
    let pieces = read_tokenizer(&read(tokenizer)?, tokens)
        .map_err(|error| format!("{tokenizer}: {error}"))?;
    let vocabulary = vocabulary(&pieces).map_err(|error| format!("{tokenizer}: {error}"))?;
    let text = read(lines)?;
    let mut lines: Vec<&[u8]> = text.split(|&byte| byte == b'\n').collect();
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    for line in lines {
        let tokens = encode(&vocabulary, line, EncodeOptions::PROMPT);
        let numbers: Vec<String> = tokens.iter().map(ToString::to_string).collect();
        println!("{}", numbers.join(" "));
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
    let tokens = |file: &LogitsFile| {
        file.records.iter().map(|record| record.token).collect::<Vec<TokenId>>()
    };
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
        Some((command, rest)) if command == "encode" => encode_lines(rest),
        _ => Err("a command: generate, encode or compare".to_owned()),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("llama2c: {message}");
            ExitCode::FAILURE
        }
    }
}
