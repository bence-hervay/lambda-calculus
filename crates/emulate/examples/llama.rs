//! Runs the float pass on a Llama released on Hugging Face, read from its
//! directory by this crate's own readers: generates greedily, or compares
//! its scores with a reference's.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example llama -- generate SmolLM2-135M \
//!     --ids 504,3575,282,4649,314 --tokens 16
//! cargo run --release -p lambda-emulate --example llama -- compare SmolLM2-135M \
//!     reference/SmolLM2-135M
//! ```
//!
//! `generate` feeds the prompt's ids (`--ids`, or the first line of a
//! reference case's `ids.txt` with `--case`) and then each token it
//! chooses, the greatest score first, and prints the text of the tokens it
//! generated.
//!
//! `compare` reads every `case-*` directory of a reference: its `ids.txt`
//! (the prompt's ids, then the ids the reference generated), and its
//! scores before each generated token, `steps.f64` and `steps.f32`, and at
//! every position of the prompt, `prompt.f32`, little-endian. It feeds the
//! same ids to each pass named by `--pass` (by default all of them, side by
//! side on as many threads), and reports for each the largest difference
//! from the reference's scores, where it is, and whether the pass's best
//! token is the reference's at every step. The passes are the float pass
//! with each `Mathematics` and the binary64 control with each `Rounding`:
//! what separates them says where a difference comes from. Each pass is
//! also held against the binary64 control at every position.

use std::process::ExitCode;
use std::time::Instant;

use lambda_emulate::float::{DoubleForward, Rounding, argmax};
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::huggingface::{Checkpoint, LlamaTensors, read_config, tokenizer_parts};
use lambda_emulate::{FloatForward, FloatModel, Mathematics, TokenId, safetensors};
use lambda_term::option::named_option;

/// A pass the comparison runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pass {
    /// The float pass, the host's elementary functions.
    Float,
    /// The float pass, each elementary function in binary64 and rounded.
    FloatDouble,
    /// The float pass, the library's exponential.
    FloatDefined,
    /// The binary64 control, every normalisation in binary64.
    Double,
    /// The binary64 control, every normalisation in binary32, as Hugging
    /// Face's Llama normalises in a run of `float64`.
    DoubleSingleNorms,
    /// The binary64 control, every result rounded to binary32 but every
    /// sum accumulated in binary64.
    DoubleSingleResults,
}

named_option! {
    Pass: "pass" {
        Float => "float",
        FloatDouble => "float-double",
        FloatDefined => "float-defined",
        Double => "double",
        DoubleSingleNorms => "double-single-norms",
        DoubleSingleResults => "double-single-results",
    }
}

/// One pass of either width.
enum Forward<'model> {
    Float(Box<FloatForward<'model>>),
    Double(Box<DoubleForward<'model>>),
}

impl<'model> Forward<'model> {
    fn new(model: &'model FloatModel, pass: Pass) -> Self {
        let float = |mathematics| Self::Float(Box::new(FloatForward::new_with(model, mathematics)));
        let double = |rounding| Self::Double(Box::new(DoubleForward::new(model, rounding)));
        match pass {
            Pass::Float => float(Mathematics::Host),
            Pass::FloatDouble => float(Mathematics::Double),
            Pass::FloatDefined => float(Mathematics::Defined),
            Pass::Double => double(Rounding::Double),
            Pass::DoubleSingleNorms => double(Rounding::SingleNorms),
            Pass::DoubleSingleResults => double(Rounding::SingleResults),
        }
    }

    /// The scores after `token`, widened.
    fn step(&mut self, token: TokenId, scores: &mut Vec<f64>) -> Result<(), String> {
        scores.clear();
        match self {
            Self::Float(pass) => {
                let logits = pass.step(token).map_err(|error| error.to_string())?;
                scores.extend(logits.iter().map(|&x| f64::from(x)));
            }
            Self::Double(pass) => {
                scores.extend_from_slice(pass.step(token).map_err(|error| error.to_string())?);
            }
        }
        Ok(())
    }
}

/// Reads the file `name` of `directory`.
fn read_file(directory: &str, name: &str) -> Result<Vec<u8>, String> {
    let path = format!("{directory}/{name}");
    std::fs::read(&path).map_err(|error| format!("{path}: {error}"))
}

/// The model of `directory`, and each token's bytes.
fn read_model(directory: &str) -> Result<(FloatModel, Vec<Vec<u8>>), String> {
    let started = Instant::now();
    let config =
        read_config(&read_file(directory, "config.json")?).map_err(|error| error.to_string())?;
    let bytes = read_file(directory, "model.safetensors")?;
    let file = safetensors::read(&bytes).map_err(|error| format!("model.safetensors: {error}"))?;
    let tensors = LlamaTensors::new(&config, &Checkpoint::single(&file))
        .map_err(|error| format!("model.safetensors: {error}"))?;
    let model =
        tensors.float_model(&config).map_err(|error| format!("model.safetensors: {error}"))?;
    let tokenizer = read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
        .map_err(|error| format!("tokenizer.json: {error}"))?;
    let parts = tokenizer_parts(&tokenizer).map_err(|error| format!("tokenizer.json: {error}"))?;
    eprintln!("read {directory} in {:.2?}", started.elapsed());
    Ok((model, parts.tokens))
}

/// Ids written as numbers between commas or white space.
fn parse_ids(text: &str) -> Result<Vec<TokenId>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|word| !word.is_empty())
        .map(|word| word.parse().map(TokenId::new).map_err(|_| format!("`{word}` is no id")))
        .collect()
}

/// The two lines of a case's `ids.txt`: the prompt's ids and the
/// generated ones.
fn read_ids(case: &str) -> Result<(Vec<TokenId>, Vec<TokenId>), String> {
    let text = String::from_utf8(read_file(case, "ids.txt")?)
        .map_err(|_| format!("{case}/ids.txt is not UTF-8"))?;
    let mut lines = text.lines();
    let prompt = parse_ids(lines.next().unwrap_or_default())?;
    let generated = parse_ids(lines.next().unwrap_or_default())?;
    if prompt.is_empty() {
        return Err(format!("{case}/ids.txt has no prompt"));
    }
    Ok((prompt, generated))
}

/// Rows of `columns` numbers of `width` bytes each, little-endian.
fn read_rows(
    case: &str,
    name: &str,
    columns: usize,
    rows: usize,
    width: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let bytes = read_file(case, name)?;
    if bytes.len() != rows * columns * width {
        return Err(format!(
            "{case}/{name} has {} bytes, not {rows} × {columns} × {width}",
            bytes.len()
        ));
    }
    let number = |chunk: &[u8]| match width {
        4 => f64::from(f32::from_le_bytes(chunk.try_into().unwrap_or_default())),
        _ => f64::from_le_bytes(chunk.try_into().unwrap_or_default()),
    };
    Ok(bytes
        .chunks_exact(columns * width)
        .map(|row| row.chunks_exact(width).map(number).collect())
        .collect())
}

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

/// A reference case: its ids and scores.
struct Case {
    name: String,
    prompt: Vec<TokenId>,
    generated: Vec<TokenId>,
    prompt_scores: Vec<Vec<f64>>,
    steps_double: Vec<Vec<f64>>,
    steps_single: Vec<Vec<f64>>,
}

/// The largest difference of a pass from a reference, and where.
#[derive(Clone, Default)]
struct Gap {
    largest: f64,
    place: String,
}

impl Gap {
    fn note(&mut self, scores: &[f64], reference: &[f64], place: impl FnOnce() -> String) {
        let (token, gap) =
            scores.iter().zip(reference).map(|(a, b)| (a - b).abs()).enumerate().fold(
                (0, 0.0),
                |best, (token, gap)| if gap > best.1 { (token, gap) } else { best },
            );
        if gap > self.largest {
            self.largest = gap;
            self.place = format!("{}, token {token}", place());
        }
    }
}

/// What a pass gives against every case.
#[derive(Default)]
struct Report {
    /// The scores after every token fed, case by case.
    scores: Vec<Vec<Vec<f64>>>,
    double: Gap,
    single: Gap,
    prompt: Gap,
    steps: usize,
    agreeing: usize,
    disagreements: Vec<String>,
    seconds: f64,
}

fn run_pass(model: &FloatModel, pass: Pass, cases: &[Case]) -> Result<Report, String> {
    let started = Instant::now();
    let mut report = Report::default();
    let mut scores = Vec::new();
    for case in cases {
        let mut forward = Forward::new(model, pass);
        let mut kept = Vec::new();
        for (position, &token) in case.prompt.iter().enumerate() {
            forward.step(token, &mut scores)?;
            report.prompt.note(&scores, &case.prompt_scores[position], || {
                format!("{} prompt position {position}", case.name)
            });
            kept.push(scores.clone());
        }
        for step in 0..case.generated.len() {
            if step > 0 {
                forward.step(case.generated[step - 1], &mut scores)?;
                kept.push(scores.clone());
            }
            let place = || format!("{} step {step}", case.name);
            report.double.note(&scores, &case.steps_double[step], place);
            report.single.note(&scores, &case.steps_single[step], place);
            let narrowed: Vec<f32> = scores.iter().map(|&x| x as f32).collect();
            let best = argmax(&narrowed).unwrap_or(0);
            report.steps += 1;
            if best == case.generated[step].index() {
                report.agreeing += 1;
            } else {
                report.disagreements.push(format!(
                    "{} step {step}: {best} where the reference took {}",
                    case.name, case.generated[step]
                ));
            }
        }
        report.scores.push(kept);
    }
    report.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

fn compare(directory: &str, reference: &str, options: &[String]) -> Result<(), String> {
    let mut passes: Vec<Pass> = Pass::ALL.to_vec();
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--pass" => {
                passes = value
                    .split(',')
                    .map(|name| name.parse().map_err(|error| format!("{error}")))
                    .collect::<Result<_, String>>()?;
            }
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    let (model, _) = read_model(directory)?;
    let vocabulary = model.shape().vocabulary();
    let mut names: Vec<String> = std::fs::read_dir(reference)
        .map_err(|error| format!("{reference}: {error}"))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("case-"))
        .collect();
    names.sort();
    let mut cases = Vec::with_capacity(names.len());
    for name in names {
        let path = format!("{reference}/{name}");
        let (prompt, generated) = read_ids(&path)?;
        let steps = generated.len();
        cases.push(Case {
            prompt_scores: read_rows(&path, "prompt.f32", vocabulary, prompt.len(), 4)?,
            steps_double: read_rows(&path, "steps.f64", vocabulary, steps, 8)?,
            steps_single: read_rows(&path, "steps.f32", vocabulary, steps, 4)?,
            name,
            prompt,
            generated,
        });
    }
    let largest = cases
        .iter()
        .flat_map(|case| case.steps_double.iter().flatten())
        .fold(0.0_f64, |largest, x| largest.max(x.abs()));
    println!(
        "{} cases, {} steps; the largest score of the reference is {largest:.3}",
        cases.len(),
        cases.iter().map(|case| case.generated.len()).sum::<usize>()
    );
    let reports: Vec<Result<Report, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = passes
            .iter()
            .map(|&pass| {
                let (model, cases) = (&model, &cases);
                scope.spawn(move || run_pass(model, pass, cases))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_else(|_| Err("a pass panicked".to_owned())))
            .collect()
    });
    let reports: Vec<Report> = reports.into_iter().collect::<Result<_, _>>()?;
    println!(
        "| pass | from steps.f64 | where | from steps.f32 | from prompt.f32 | where | best token as the reference's | seconds |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for (pass, report) in passes.iter().zip(&reports) {
        println!(
            "| {pass} | {:.3e} | {} | {:.3e} | {:.3e} | {} | {} of {} | {:.1} |",
            report.double.largest,
            report.double.place,
            report.single.largest,
            report.prompt.largest,
            report.prompt.place,
            report.agreeing,
            report.steps,
            report.seconds
        );
        for disagreement in &report.disagreements {
            println!("  {pass}: {disagreement}");
        }
    }
    // Every pass against the binary64 control, which takes the same
    // steps, at every position fed: the rounding of the narrower pass.
    if let Some(control) = passes.iter().position(|&pass| pass == Pass::Double) {
        println!();
        println!("| pass | from the double pass, every position | where |");
        println!("|---|---|---|");
        for (pass, report) in passes.iter().zip(&reports) {
            let mut gap = Gap::default();
            for ((case, ours), theirs) in
                cases.iter().zip(&report.scores).zip(&reports[control].scores)
            {
                for (position, (ours, theirs)) in ours.iter().zip(theirs).enumerate() {
                    let positions = case.prompt.len() + case.generated.len() - 1;
                    gap.note(ours, theirs, || {
                        format!("{} position {position} of {positions}", case.name)
                    });
                }
            }
            println!("| {pass} | {:.3e} | {} |", gap.largest, gap.place);
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.as_slice() {
        [command, directory, options @ ..] if command == "generate" => generate(directory, options),
        [command, directory, reference, options @ ..] if command == "compare" => {
            compare(directory, reference, options)
        }
        _ => Err("generate DIRECTORY (--ids IDS | --case CASE) [--tokens N] [--pass PASS]\n\
                  compare DIRECTORY REFERENCE [--pass PASS,PASS]"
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
