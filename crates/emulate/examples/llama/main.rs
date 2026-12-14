//! Runs a Llama released on Hugging Face, read from its directory by this
//! crate's own readers: generates greedily with the float pass, compares
//! the float pass with a reference's scores, measures integer forms of the
//! model against the float pass, and projects what a token costs as terms.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example llama -- generate SmolLM2-135M \
//!     --ids 504,3575,282,4649,314 --tokens 16
//! cargo run --release -p lambda-emulate --example llama -- compare SmolLM2-135M \
//!     reference/SmolLM2-135M
//! cargo run --release -p lambda-emulate --example llama -- widths SmolLM2-135M \
//!     --prose prose.tsv --reference reference/SmolLM2-135M
//! cargo run --release -p lambda-emulate --example llama -- project SmolLM2-135M \
//!     --prose prose.tsv --configurations w12a10
//! ```
//!
//! `generate` feeds the prompt's ids (`--ids`, or the first line of a
//! reference case's `ids.txt` with `--case`) and then each token it
//! chooses, the greatest score first, and prints the text of the tokens it
//! generated.
//!
//! `compare` reads every `case-*` directory of a reference: its `ids.txt`
//! (the prompt's ids, then the ids the reference generated), and its
//! scores before each generated token, `steps.f32` and, where it has it,
//! `steps.f64`, and at every position of the prompt, `prompt.f32`,
//! little-endian. It feeds the same ids to each pass named by `--pass` (by
//! default all of them, side by side on as many threads), and reports for
//! each the largest difference from the reference's scores, where it is,
//! and whether the pass's best token is the reference's at every step. The
//! passes are the float pass with each `Mathematics` and the binary64
//! control with each `Rounding`: what separates them says where a
//! difference comes from. Each pass is also held against the binary64
//! control at every position.
//!
//! `widths` and `project` read prose as windows of ids, one a line: a
//! category, an origin and an offset, then the ids, separated by tabs.
//! `widths` holds integer forms of the model at several widths against the
//! float pass on them and on a reference's cases; `project` runs a form as
//! the library's Llama and projects its beta-steps a token from a sample
//! of its applications reduced as terms. Each module says more.

use std::process::ExitCode;
use std::time::Instant;

use lambda_emulate::TokenId;
use lambda_emulate::float::argmax;

mod compare;
mod forms;
mod project;
mod reading;
mod shown;
mod token;
mod widths;

use self::compare::{Forward, Pass};
use self::reading::{parse_ids, read_ids, read_model};

fn generate(directory: &str, options: &[String]) -> Result<(), String> {
    let mut prompt = Vec::new();
    let mut tokens = 16;
    let mut pass = Pass::Float;
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--ids" => prompt = parse_ids(value)?,
            "--case" => prompt = read_ids(value)?.0,
            "--tokens" => tokens = value.parse().map_err(|_| format!("`{value}` is no count"))?,
            "--pass" => pass = value.parse().map_err(|error| format!("{error}"))?,
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    let Some(&last) = prompt.last() else { return Err("no prompt: --ids or --case".to_owned()) };
    let (model, pieces) = read_model(directory)?;
    let mut forward = Forward::new(&model, pass);
    let mut scores = Vec::new();
    let started = Instant::now();
    for &token in &prompt[..prompt.len() - 1] {
        forward.step(token, &mut scores)?;
    }
    let mut token = last;
    for _ in 0..tokens {
        forward.step(token, &mut scores)?;
        let narrowed: Vec<f32> = scores.iter().map(|&x| x as f32).collect();
        let best = argmax(&narrowed).and_then(|best| u32::try_from(best).ok()).unwrap_or(0);
        token = TokenId::new(best);
        let piece = pieces.get(token.index()).map_or(&b"?"[..], Vec::as_slice);
        print!("{}", String::from_utf8_lossy(piece));
    }
    println!();
    eprintln!(
        "{} positions of the {pass} pass in {:.1} s",
        prompt.len() - 1 + tokens,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.as_slice() {
        [command, directory, options @ ..] if command == "generate" => generate(directory, options),
        [command, directory, reference, options @ ..] if command == "compare" => {
            compare::compare(directory, reference, options)
        }
        [command, directory, options @ ..] if command == "widths" => {
            widths::widths(directory, options)
        }
        [command, directory, options @ ..] if command == "project" => {
            project::project(directory, options)
        }
        [command, directory, options @ ..] if command == "forms" => {
            forms::forms(directory, options)
        }
        [command, directory, options @ ..] if command == "token" => {
            token::token(directory, options)
        }
        _ => Err("generate DIRECTORY (--ids IDS | --case CASE) [--tokens N] [--pass PASS]\n\
                  compare DIRECTORY REFERENCE [--pass PASS,PASS]\n\
                  widths DIRECTORY [--prose FILE] [--reference REFERENCE] \
                  [--configurations wWaA,…] [--threads T] [--positions N]\n\
                  project DIRECTORY --prose FILE [--window W] [--configurations wWaA,…] \
                  [--positions N] [--measured M] [--rate R] [--vector-rate R] [--seed S] \
                  [--parallel P]\n\
                  forms DIRECTORY --prose FILE [--window W] [--configuration C] \
                  [--lengths 1,64,256] [--capture P] [--layers L,…] [--forms digits,multipliers] \
                  [--classifier-first N] [--classifier-sample N] [--rescale-sample N] \
                  [--attention-rate R] [--vector-rate R] [--parallel P] [--seed S]\n\
                  token DIRECTORY (--ids IDS | --prompt TEXT) [--generate N] [--configuration C] [--native NAMES | --reduce-all] [--ledger FILE] [--float] \
                  [--window W,K [--end ID|none] [--temperature T] [--seed S] [--check-last] [--show COLUMNSxROWS [--show-frames DIRECTORY]]] [--policy P] [--young OBJECTS] \
                  [--list FILE] [--write-suggested DIRECTORY] [--write-entry N=FILE] \
                  [--timelapse DIRECTORY [--timelapse-frames N] [--timelapse-size WxH] [--timelapse-limit NODES]]"
            .to_owned()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("llama: {message}");
            ExitCode::FAILURE
        }
    }
}
