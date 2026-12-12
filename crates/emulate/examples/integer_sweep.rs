//! Measures how closely integer forms of a llama2.c model follow its
//! float form, across the widths of the integer definition.
//!
//! The float model writes text of its own at temperature one, and every
//! configuration is fed that text: the table gives, per configuration,
//! how often both choose the same token, the mean and largest divergence
//! of the distributions, both models' loss on the text, and the bits the
//! integer pass's quantities reached.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example integer_sweep -- stories260K.bin \
//!     --tokens 10000 --seed 1
//! ```

use std::process::ExitCode;

use lambda_emulate::agreement::{Agreement, teacher_forced, written_sequences};
use lambda_emulate::integer::{Fraction, IntegerModel, QuantiseOptions, Quantity};
use lambda_emulate::llama2c::read_checkpoint;
use lambda_emulate::{Choice, FloatModel, TokenId};

/// A configuration and its name.
struct Configuration {
    name: String,
    options: QuantiseOptions,
}

/// The default, then the default with one width changed at a time.
fn configurations(base: QuantiseOptions) -> Vec<Configuration> {
    let mut all = vec![Configuration { name: "default".to_owned(), options: base }];
    let mut vary = |name: &str, values: &[u32], set: fn(&mut QuantiseOptions, u32)| {
        for &value in values {
            let mut options = base;
            set(&mut options, value);
            if options != base {
                all.push(Configuration { name: format!("{name} {value}"), options });
            }
        }
    };
    vary("weight bits", &[2, 3, 4, 5, 6, 7], |o, v| o.weight_bits = v);
    vary("classifier bits", &[4, 5, 6, 7], |o, v| o.classifier_bits = v);
    vary("multiplier bits", &[6, 8, 12], |o, v| o.multiplier_bits = v);
    vary("residual", &[4, 6, 8, 12], |o, v| o.residual = Fraction(v));
    vary("normalised", &[6, 7, 8, 9, 12], |o, v| o.normalised = Fraction(v));
    vary("norm reciprocal bits", &[20, 24], |o, v| o.norm_reciprocal_bits = v);
    vary("query", &[3, 4, 5, 6, 7, 10], |o, v| o.query = Fraction(v));
    vary("key", &[3, 4, 5, 6, 7, 10], |o, v| o.key = Fraction(v));
    vary("value", &[3, 4, 5, 6, 7, 10], |o, v| o.value = Fraction(v));
    vary("rotary", &[6, 8, 10, 12], |o, v| o.rotary = Fraction(v));
    vary("exponent", &[2, 3, 4, 5, 6], |o, v| o.exponent = Fraction(v));
    vary("power", &[6, 8, 10, 12], |o, v| o.power = Fraction(v));
    vary("attention reciprocal bits", &[8, 10, 12], |o, v| o.attention_reciprocal_bits = v);
    vary("attended", &[3, 4, 5, 6, 7, 10], |o, v| o.attended = Fraction(v));
    vary("gate", &[3, 4, 5, 6, 7, 10], |o, v| o.gate = Fraction(v));
    vary("up", &[3, 4, 5, 6, 7, 10], |o, v| o.up = Fraction(v));
    vary("hidden", &[3, 4, 5, 6, 7, 10], |o, v| o.hidden = Fraction(v));
    vary("logits", &[2, 4, 6], |o, v| o.logits = Fraction(v));
    all
}

/// Every width wide: how near the integer pass can come at all.
const WIDE: QuantiseOptions = QuantiseOptions {
    weight_bits: 16,
    classifier_bits: 16,
    multiplier_bits: 24,
    residual: Fraction(16),
    normalised: Fraction(16),
    norm_reciprocal_bits: 40,
    query: Fraction(16),
    key: Fraction(16),
    value: Fraction(16),
    rotary: Fraction(20),
    exponent: Fraction(8),
    power: Fraction(20),
    attention_reciprocal_bits: 24,
    attended: Fraction(16),
    gate: Fraction(16),
    up: Fraction(16),
    hidden: Fraction(16),
    logits: Fraction(12),
};

/// Each width at the narrowest that alone costs no more than a tenth of a
/// point of agreement in the sweep of one width at a time.
const LEAN: QuantiseOptions = QuantiseOptions {
    weight_bits: 8,
    classifier_bits: 8,
    multiplier_bits: 12,
    residual: Fraction(8),
    normalised: Fraction(9),
    norm_reciprocal_bits: 30,
    query: Fraction(5),
    key: Fraction(6),
    value: Fraction(6),
    rotary: Fraction(10),
    exponent: Fraction(3),
    power: Fraction(8),
    attention_reciprocal_bits: 10,
    attended: Fraction(6),
    gate: Fraction(7),
    up: Fraction(6),
    hidden: Fraction(7),
    logits: Fraction(4),
};

/// Whole configurations: the default, everything wide, the weights alone
/// narrow or wide, and lean choices of every width at once.
fn combinations() -> Vec<Configuration> {
    let named = |name: &str, options| Configuration { name: name.to_owned(), options };
    let weights = |options: QuantiseOptions, bits| QuantiseOptions {
        weight_bits: bits,
        classifier_bits: bits,
        ..options
    };
    let narrower = QuantiseOptions {
        query: Fraction(4),
        key: Fraction(5),
        value: Fraction(5),
        attended: Fraction(5),
        gate: Fraction(6),
        up: Fraction(5),
        hidden: Fraction(6),
        ..LEAN
    };
    let small_tables = QuantiseOptions {
        exponent: Fraction(4),
        power: Fraction(10),
        attention_reciprocal_bits: 10,
        ..QuantiseOptions::DEFAULT
    };
    vec![
        named("default", QuantiseOptions::DEFAULT),
        named("default, small softmax table", small_tables),
        named("wide", WIDE),
        named("wide, weights 8", weights(WIDE, 8)),
        named("default, weights 10", weights(QuantiseOptions::DEFAULT, 10)),
        named("default, weights 12", weights(QuantiseOptions::DEFAULT, 12)),
        named("lean", LEAN),
        named("lean, weights 10", weights(LEAN, 10)),
        named("narrower", narrower),
        named("narrower, weights 10", weights(narrower, 10)),
    ]
}

/// A row of the table.
fn row(name: &str, agreement: &Agreement, zeros: f64) -> String {
    let (float, integer) = agreement.mean_losses();
    let bits = |quantity| agreement.magnitudes.bits(quantity);
    format!(
        "| {name} | {:.2} | {:.5} | {:.3} | {float:.4} | {integer:.4} | {:.1} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
        100.0 * agreement.same_choice_rate(),
        agreement.mean_divergence(),
        agreement.largest_divergence,
        100.0 * zeros,
        bits(Quantity::Residual),
        bits(Quantity::Root),
        bits(Quantity::Normalised),
        bits(Quantity::Query),
        bits(Quantity::Key),
        bits(Quantity::Value),
        bits(Quantity::Score),
        bits(Quantity::Attended),
        bits(Quantity::Gate),
        bits(Quantity::Up),
        bits(Quantity::Hidden),
        bits(Quantity::Logit),
    )
}

/// What the command line asked for.
struct Request {
    checkpoint: String,
    tokens: usize,
    seed: u64,
    threads: usize,
    only_default: bool,
    /// Whether to measure whole configurations rather than one width at a time.
    combined: bool,
}

fn request(arguments: &[String]) -> Result<Request, String> {
    let [checkpoint, options @ ..] = arguments else {
        return Err(
            "CHECKPOINT [--tokens N] [--seed S] [--threads T] [--only-default | --combined]"
                .to_owned(),
        );
    };
    let mut request = Request {
        checkpoint: checkpoint.clone(),
        tokens: 10_000,
        seed: 1,
        threads: std::thread::available_parallelism().map_or(1, usize::from),
        only_default: false,
        combined: false,
    };
    let mut options = options.iter();
    while let Some(option) = options.next() {
        if option == "--only-default" {
            request.only_default = true;
            continue;
        }
        if option == "--combined" {
            request.combined = true;
            continue;
        }
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        let number = || format!("`{option}` is a number, not `{value}`");
        match option.as_str() {
            "--tokens" => request.tokens = value.parse().map_err(|_| number())?,
            "--seed" => request.seed = value.parse().map_err(|_| number())?,
            "--threads" => request.threads = value.parse().map_err(|_| number())?,
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    Ok(request)
}

/// Measures one configuration.
fn measure(
    model: &FloatModel,
    sequences: &[Vec<TokenId>],
    configuration: &Configuration,
) -> Result<String, String> {
    let integer =
        IntegerModel::quantise(model, configuration.options).map_err(|error| error.to_string())?;
    let (zeros, all) = integer.zero_weights();
    let agreement =
        teacher_forced(model, &integer, sequences).map_err(|error| error.to_string())?;
    Ok(row(&configuration.name, &agreement, zeros as f64 / all as f64))
}

fn run(request: &Request) -> Result<(), String> {
    let bytes = std::fs::read(&request.checkpoint)
        .map_err(|error| format!("{}: {error}", request.checkpoint))?;
    let model = read_checkpoint(&bytes).map_err(|error| error.to_string())?.model;
    let sequences =
        written_sequences(&model, request.tokens, Choice::Temperature(1.0), request.seed)
            .map_err(|error| error.to_string())?;
    let written: usize = sequences.iter().map(Vec::len).sum();
    println!(
        "{written} tokens in {} sequences written by the float model at temperature 1, seed {}\n",
        sequences.len(),
        request.seed
    );
    println!(
        "| configuration | same choice % | divergence (nats) | largest | float loss | integer loss | zero weights % | residual bits | root | normalised | query | key | value | score | attended | gate | up | hidden | logit |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut configurations =
        if request.combined { combinations() } else { configurations(QuantiseOptions::DEFAULT) };
    if request.only_default {
        configurations.truncate(1);
    }
    let rows: Vec<Result<String, String>> = std::thread::scope(|scope| {
        let chunk = configurations.len().div_ceil(request.threads.max(1));
        let handles: Vec<_> = configurations
            .chunks(chunk.max(1))
            .map(|chunk| {
                let (model, sequences) = (&model, &sequences);
                scope.spawn(move || {
                    chunk.iter().map(|c| measure(model, sequences, c)).collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|handle| handle.join().expect("a measuring thread")).collect()
    });
    for row in rows {
        println!("{}", row?);
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match request(&arguments).and_then(|request| run(&request)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("integer_sweep: {message}");
            ExitCode::FAILURE
        }
    }
}
