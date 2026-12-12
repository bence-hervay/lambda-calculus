//! Runs a llama2.c model's integer definition staged: every step a
//! component application, the products of matrices and vectors reduced as
//! the library's terms and compared with the native pass, the other steps
//! native until they have terms. Prints the text as it goes, then the
//! report of every kind of step and the cost of every shape of product.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example staged -- \
//!     stories260K.bin tok512.bin --prompt "Once upon a time" --tokens 4
//! ```
//!
//! `--reduce` names the kinds of step that follow `--policy` (by default
//! `weight-product` and `compare`); every other kind runs natively.
//! A policy is `compare`, `lambda`, `native` or `sample:N`. Every
//! position's logits are also computed natively and must be the same.

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use lambda_emulate::integer::{IntegerForward, IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{
    BEGINNING, EncodeOptions, decode, encode, read_checkpoint, read_tokenizer, vocabulary,
};
use lambda_emulate::staged::{Policies, Policy, RunOptions, Runner, Step, TermSteps};
use lambda_emulate::{Choice, Sampler};
use lambda_library::StandardLibrary;

/// What the run is asked for.
struct Request {
    checkpoint: String,
    tokenizer: String,
    prompt: String,
    tokens: usize,
    reduce: Vec<Step>,
    policy: Policy,
}

fn request(arguments: &[String]) -> Result<Request, String> {
    let [checkpoint, tokenizer, options @ ..] = arguments else {
        return Err("CHECKPOINT TOKENIZER [--prompt TEXT] [--tokens N] [--reduce STEP,STEP] \
                    [--policy POLICY]"
            .to_owned());
    };
    let mut request = Request {
        checkpoint: checkpoint.clone(),
        tokenizer: tokenizer.clone(),
        prompt: "Once upon a time".to_owned(),
        tokens: 4,
        reduce: vec![Step::WeightProduct],
        policy: Policy::Compare,
    };
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--prompt" => request.prompt.clone_from(value),
            "--tokens" => {
                request.tokens = value.parse().map_err(|_| format!("`{value}` is no count"))?;
            }
            "--reduce" => {
                request.reduce = value
                    .split(',')
                    .map(|name| name.parse().map_err(|error| format!("{error}")))
                    .collect::<Result<_, String>>()?;
            }
            "--policy" => request.policy = value.parse().map_err(|error| format!("{error}"))?,
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    Ok(request)
}

fn run(request: &Request) -> Result<(), String> {
    let read = |path: &str| std::fs::read(path).map_err(|error| format!("{path}: {error}"));
    let model = read_checkpoint(&read(&request.checkpoint)?)
        .map_err(|error| format!("{}: {error}", request.checkpoint))?
        .model;
    let pieces = read_tokenizer(&read(&request.tokenizer)?, model.shape().vocabulary())
        .map_err(|error| format!("{}: {error}", request.tokenizer))?;
    let vocabulary = vocabulary(&pieces).map_err(|error| error.to_string())?;
    let integer = IntegerModel::quantise(&model, QuantiseOptions::DEFAULT)
        .map_err(|error| error.to_string())?;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let policies =
        request.reduce.iter().fold(Policies::uniform(Policy::Native), |policies, &step| {
            policies.with(step, request.policy)
        });
    let mut runner = Runner::new(RunOptions { policies, ..RunOptions::DEFAULT });
    let mut steps = TermSteps::new(&mut runner, library.store_mut(), &components);
    let mut forward = IntegerForward::new(&integer);
    let mut native = IntegerForward::new(&integer);
    let mut sampler = Sampler::new(Choice::Greedy, 0);
    let prompt = encode(&vocabulary, request.prompt.as_bytes(), EncodeOptions::PROMPT);
    let mut token = prompt[0];
    let mut text = Vec::new();
    let positions = prompt.len() - 1 + request.tokens;
    let started = Instant::now();
    for position in 0..positions {
        let step_started = Instant::now();
        let logits = forward.step_with(token, &mut steps).map_err(|error| error.to_string())?;
        let scores: Vec<f32> = logits.iter().map(|&logit| logit as f32).collect();
        let expected = native.step(token).map_err(|error| error.to_string())?;
        if logits != expected {
            return Err(format!("position {position}: the staged logits are not the native ones"));
        }
        let next = match prompt.get(position + 1) {
            Some(&forced) => forced,
            None => sampler.choose(&scores),
        };
        if next == BEGINNING {
            break;
        }
        decode(&vocabulary, token, next, &mut text).map_err(|error| error.to_string())?;
        eprintln!(
            "position {position}: token {next} after {:.2} s: {}",
            step_started.elapsed().as_secs_f64(),
            String::from_utf8_lossy(&text)
        );
        token = next;
    }
    let shapes = steps.shapes().clone();
    drop(steps);
    println!("{}\n", String::from_utf8_lossy(&text));
    println!(
        "{positions} positions in {:.1} s; the store holds {} nodes\n",
        started.elapsed().as_secs_f64(),
        library.store().len()
    );
    print!("{}", runner.report());
    println!("\n| step | rows | columns | reduced | beta-steps a step | beta-steps a product |");
    println!("|---|---|---|---|---|---|");
    for ((step, rows, columns), cost) in shapes {
        let a_step = cost.beta_steps as f64 / cost.reduced as f64;
        println!(
            "| {step} | {rows} | {columns} | {} | {a_step:.0} | {:.1} |",
            cost.reduced,
            a_step / (rows * columns) as f64
        );
    }
    std::io::stdout().flush().map_err(|error| error.to_string())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match request(&arguments).and_then(|request| run(&request)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("staged: {message}");
            ExitCode::FAILURE
        }
    }
}
