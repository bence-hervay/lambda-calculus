//! Runs `BitNet` b1.58, read from its directory by this crate's own
//! readers, with the forward pass of `lambda_emulate::bitnet`, and holds
//! it against a reference's scores and streams.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example bitnet -- compare \
//!     bitnet-b1.58-2B-4T reference/bitnet-b1.58-2B-4T-binary64
//! ```
//!
//! `compare` reads every `case-*` directory of the reference: `ids.txt`
//! (the prompt's ids on the first line, the ids generated after it on the
//! second), and, little-endian binary64, `prompt.f64` (the scores of every
//! token after each position of the prompt), `steps.f64` (the scores
//! before each generated id) and `hidden.f64` (the stream after the
//! embedding and after each layer, at every position of the prompt). It
//! feeds the same ids to the pass in each format named by `--format`
//! (`binary64,binary32` by default) and reports, case by case: the largest
//! difference of a score on the prompt and on the steps; the first stream
//! that differs by more than `--threshold` (10⁻⁹ by default), and the
//! largest difference of each stream with `--layers`, where the streams
//! are those after the embedding, after each layer but the last, and the
//! last normalised with the final gains, which is what the reference's
//! last stream is; at how many positions the best token is the reference's;
//! and the seconds a position took. With both formats it holds binary32
//! against binary64 at every position compared. Cases run on `--threads`
//! threads (one by default, so that a position's time is that of one
//! core); the peak memory of the process is printed at the end.
//!
//! The files are read by this crate's own readers; nothing in the
//! directories is executed.

use std::process::ExitCode;
use std::time::Instant;

use lambda_emulate::bitnet::{BitNetForward, BitNetModel, Float, StreamStage};
use lambda_emulate::float::argmax;
use lambda_emulate::huggingface::bitnet::{self, BitNetTensors};
use lambda_emulate::huggingface::{Checkpoint, INDEX_FILE, SINGLE_FILE, ShardIndex, read_index};
use lambda_emulate::safetensors::{self, Safetensors};
use lambda_emulate::{Shape, TokenId};

/// Reads the file `name` of `directory`.
fn read_file(directory: &str, name: &str) -> Result<Vec<u8>, String> {
    let path = format!("{directory}/{name}");
    std::fs::read(&path).map_err(|error| format!("{path}: {error}"))
}

/// The bytes of a checkpoint's files: `model.safetensors` alone, or the
/// index and the files it names, in its order.
struct CheckpointBytes {
    index: Option<ShardIndex>,
    files: Vec<Vec<u8>>,
}

fn read_checkpoint_bytes(directory: &str) -> Result<CheckpointBytes, String> {
    if std::path::Path::new(&format!("{directory}/{SINGLE_FILE}")).exists() {
        return Ok(CheckpointBytes {
            index: None,
            files: vec![read_file(directory, SINGLE_FILE)?],
        });
    }
    let index = read_index(&read_file(directory, INDEX_FILE)?)
        .map_err(|error| format!("{INDEX_FILE}: {error}"))?;
    let files =
        index.files().iter().map(|name| read_file(directory, name)).collect::<Result<_, _>>()?;
    Ok(CheckpointBytes { index: Some(index), files })
}

fn read_checkpoint(
    bytes: &CheckpointBytes,
) -> Result<(Vec<Safetensors<'_>>, Checkpoint<'_>), String> {
    let names: Vec<&str> = match &bytes.index {
        Some(index) => index.files().iter().map(String::as_str).collect(),
        None => vec![SINGLE_FILE],
    };
    let files = bytes
        .files
        .iter()
        .zip(&names)
        .map(|(file, name)| safetensors::read(file).map_err(|error| format!("{name}: {error}")))
        .collect::<Result<Vec<_>, _>>()?;
    let checkpoint = match &bytes.index {
        Some(index) => Checkpoint::sharded(index, &files).map_err(|error| error.to_string())?,
        None => Checkpoint::single(&files[0]),
    };
    Ok((files, checkpoint))
}

/// Ids written as numbers between white space.
fn parse_ids(text: &str) -> Result<Vec<TokenId>, String> {
    text.split_whitespace()
        .map(|word| word.parse().map(TokenId::new).map_err(|_| format!("`{word}` is no id")))
        .collect()
}

/// `rows` rows of `columns` little-endian binary64 numbers.
fn read_rows(case: &str, name: &str, rows: usize, columns: usize) -> Result<Vec<Vec<f64>>, String> {
    let bytes = read_file(case, name)?;
    if bytes.len() != rows * columns * 8 {
        return Err(format!("{case}/{name} has {} bytes, not {rows} × {columns} × 8", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(columns * 8)
        .map(|row| {
            row.chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap_or_default()))
                .collect()
        })
        .collect())
}

/// A reference case.
struct Case {
    name: String,
    prompt: Vec<TokenId>,
    generated: Vec<TokenId>,
    /// After every position of the prompt.
    prompt_scores: Vec<Vec<f64>>,
    /// Before every generated id.
    step_scores: Vec<Vec<f64>>,
    /// `hidden[stage][position]`: stage 0 after the embedding, stage `n`
    /// after layer `n − 1`.
    hidden: Vec<Vec<Vec<f64>>>,
}

fn read_case(path: &str, name: String, shape: &Shape) -> Result<Case, String> {
    let text = String::from_utf8(read_file(path, "ids.txt")?)
        .map_err(|_| format!("{path}/ids.txt is not UTF-8"))?;
    let mut lines = text.lines();
    let prompt = parse_ids(lines.next().unwrap_or_default())?;
    let generated = parse_ids(lines.next().unwrap_or_default())?;
    if prompt.is_empty() || generated.is_empty() {
        return Err(format!("{path}/ids.txt needs a prompt and generated ids"));
    }
    let vocabulary = shape.vocabulary();
    let stages = shape.layers() + 1;
    let hidden = read_rows(path, "hidden.f64", stages * prompt.len(), shape.width())?;
    let hidden = hidden.chunks_exact(prompt.len()).map(<[Vec<f64>]>::to_vec).collect();
    Ok(Case {
        prompt_scores: read_rows(path, "prompt.f64", prompt.len(), vocabulary)?,
        step_scores: read_rows(path, "steps.f64", generated.len(), vocabulary)?,
        hidden,
        name,
        prompt,
        generated,
    })
}

/// The largest `|a − b|` over two rows.
fn largest_difference(ours: &[f64], theirs: &[f64]) -> f64 {
    ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// The first greatest entry.
fn best(scores: &[f64]) -> usize {
    let mut best = 0;
    for (index, &score) in scores.iter().enumerate() {
        if score > scores[best] {
            best = index;
        }
    }
    best
}

/// What one format gives on one case.
struct Outcome {
    /// The scores at every position compared: the prompt's, then the
    /// steps' after the first (which is the prompt's last).
    scores: Vec<Vec<f64>>,
    prompt_largest: f64,
    steps_largest: f64,
    /// The largest difference of each stream the reference has, over the
    /// prompt: after the embedding, after each layer but the last, and
    /// normalised with the final gains (the reference's last stream is
    /// after the final normalisation, not after the last layer).
    stages: Vec<f64>,
    best_prompt: usize,
    best_steps: usize,
    best_generated: usize,
    disagreements: Vec<String>,
    positions: usize,
    seconds: f64,
}

fn run_case<F: Float>(model: &BitNetModel<'_>, case: &Case) -> Result<Outcome, String> {
    let started = Instant::now();
    let layers = model.shape().layers();
    let mut forward = BitNetForward::<F>::new(model);
    let mut outcome = Outcome {
        scores: Vec::new(),
        prompt_largest: 0.0,
        steps_largest: 0.0,
        stages: vec![0.0; layers + 1],
        best_prompt: 0,
        best_steps: 0,
        best_generated: 0,
        disagreements: Vec::new(),
        positions: 0,
        seconds: 0.0,
    };
    for (position, &token) in case.prompt.iter().enumerate() {
        let stages = &mut outcome.stages;
        let scores = forward
            .step_observed(token, |stage, stream| {
                let index = match stage {
                    StreamStage::Embedding => 0,
                    StreamStage::Layer(layer) if layer + 1 < layers => layer + 1,
                    StreamStage::Layer(_) => return,
                    StreamStage::Final => layers,
                };
                let stream: Vec<f64> = stream.iter().map(|x| x.to_f64()).collect();
                let gap = largest_difference(&stream, &case.hidden[index][position]);
                stages[index] = stages[index].max(gap);
            })
            .map_err(|error| error.to_string())?;
        let scores: Vec<f64> = scores.iter().map(|x| x.to_f64()).collect();
        let theirs = &case.prompt_scores[position];
        outcome.prompt_largest = outcome.prompt_largest.max(largest_difference(&scores, theirs));
        if best(&scores) == best(theirs) {
            outcome.best_prompt += 1;
        } else {
            outcome.disagreements.push(format!(
                "prompt position {position}: {} where the reference has {}",
                best(&scores),
                best(theirs)
            ));
        }
        outcome.scores.push(scores);
    }
    for step in 0..case.generated.len() {
        if step > 0 {
            let scores =
                forward.step(case.generated[step - 1]).map_err(|error| error.to_string())?;
            outcome.scores.push(scores.iter().map(|x| x.to_f64()).collect());
        }
        let scores = &outcome.scores[outcome.scores.len() - 1];
        let theirs = &case.step_scores[step];
        outcome.steps_largest = outcome.steps_largest.max(largest_difference(scores, theirs));
        if best(scores) == best(theirs) {
            outcome.best_steps += 1;
        } else {
            outcome.disagreements.push(format!(
                "step {step}: {} where the reference has {}",
                best(scores),
                best(theirs)
            ));
        }
        if best(scores) == case.generated[step].index() {
            outcome.best_generated += 1;
        }
    }
    outcome.positions = case.prompt.len() + case.generated.len() - 1;
    outcome.seconds = started.elapsed().as_secs_f64();
    Ok(outcome)
}

/// A format the comparison runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Format {
    Binary64,
    Binary32,
}

impl Format {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "binary64" => Ok(Self::Binary64),
            "binary32" => Ok(Self::Binary32),
            _ => Err(format!("`{name}` is no format; the formats are binary64 and binary32")),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Binary64 => "binary64",
            Self::Binary32 => "binary32",
        }
    }
}

/// The peak and current resident memory of the process, in bytes, where
/// the system says.
fn memory() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| -> Option<u64> {
        let line = status.lines().find(|line| line.starts_with(name))?;
        let kilobytes: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kilobytes * 1024)
    };
    Some((field("VmHWM:")?, field("VmRSS:")?))
}

fn gigabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

struct Options {
    formats: Vec<Format>,
    threads: usize,
    threshold: f64,
    cases: Option<Vec<String>>,
    layers: bool,
}

fn options(arguments: &[String]) -> Result<Options, String> {
    let mut options = Options {
        formats: vec![Format::Binary64, Format::Binary32],
        threads: 1,
        threshold: 1e-9,
        cases: None,
        layers: false,
    };
    let mut arguments = arguments.iter();
    while let Some(option) = arguments.next() {
        if option == "--layers" {
            options.layers = true;
            continue;
        }
        let value = arguments.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--format" => {
                options.formats = value.split(',').map(Format::parse).collect::<Result<_, _>>()?;
            }
            "--threads" => {
                options.threads = value
                    .parse()
                    .ok()
                    .filter(|&threads| threads > 0)
                    .ok_or_else(|| format!("`{value}` is no number of threads"))?;
            }
            "--threshold" => {
                options.threshold =
                    value.parse().map_err(|_| format!("`{value}` is no threshold"))?;
            }
            "--cases" => options.cases = Some(value.split(',').map(str::to_owned).collect()),
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    Ok(options)
}

fn compare(directory: &str, reference: &str, arguments: &[String]) -> Result<(), String> {
    let options = options(arguments)?;
    let started = Instant::now();
    let config = bitnet::read_config(&read_file(directory, "config.json")?)
        .map_err(|error| format!("config.json: {error}"))?;
    let bytes = read_checkpoint_bytes(directory)?;
    let (_files, checkpoint) = read_checkpoint(&bytes)?;
    let tensors = BitNetTensors::new(&config, &checkpoint).map_err(|error| error.to_string())?;
    let model = BitNetModel::new(&config, &tensors).map_err(|error| error.to_string())?;
    let shape = *model.shape();
    let resident = memory().map_or(0, |(_, resident)| resident);
    eprintln!(
        "read {directory} in {:.2?}; {:.2} GB resident",
        started.elapsed(),
        gigabytes(resident)
    );
    let mut names: Vec<String> = std::fs::read_dir(reference)
        .map_err(|error| format!("{reference}: {error}"))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("case-"))
        .filter(|name| options.cases.as_ref().is_none_or(|cases| cases.contains(name)))
        .collect();
    names.sort();
    let cases = names
        .into_iter()
        .map(|name| read_case(&format!("{reference}/{name}"), name, &shape))
        .collect::<Result<Vec<_>, _>>()?;
    let jobs: Vec<(Format, usize)> = options
        .formats
        .iter()
        .flat_map(|&format| (0..cases.len()).map(move |case| (format, case)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Vec<(usize, Result<Outcome, String>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..options.threads.min(jobs.len()))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(format, case)) = jobs.get(job) else { break };
                        let outcome = match format {
                            Format::Binary64 => run_case::<f64>(&model, &cases[case]),
                            Format::Binary32 => run_case::<f32>(&model, &cases[case]),
                        };
                        done.push((job, outcome));
                    }
                    done
                })
            })
            .collect();
        handles.into_iter().map(|handle| handle.join().unwrap_or_default()).collect()
    });
    let mut outcomes: Vec<Option<Outcome>> = (0..jobs.len()).map(|_| None).collect();
    for (job, outcome) in results.into_iter().flatten() {
        outcomes[job] = Some(outcome?);
    }
    let outcome = |format: Format, case: usize| {
        let job = jobs.iter().position(|&job| job == (format, case)).expect("every job");
        outcomes[job].as_ref().expect("every job ran")
    };
    for &format in &options.formats {
        println!("{}:", format.name());
        println!(
            "| case | positions | prompt, largest | steps, largest | first stream over {:.0e} | final stream | best as the reference's, prompt | steps | generated | seconds a position |",
            options.threshold
        );
        println!("|---|---|---|---|---|---|---|---|---|---|");
        for (number, case) in cases.iter().enumerate() {
            let result = outcome(format, number);
            let first = result.stages.iter().position(|&gap| gap > options.threshold).map_or(
                "none".to_owned(),
                |stage| match stage {
                    0 => "embedding".to_owned(),
                    stage if stage == shape.layers() => "final".to_owned(),
                    stage => format!("layer {}", stage - 1),
                },
            );
            println!(
                "| {} | {} | {:.3e} | {:.3e} | {first} | {:.3e} | {} of {} | {} of {} | {} of {} | {:.3} |",
                case.name,
                result.positions,
                result.prompt_largest,
                result.steps_largest,
                result.stages[shape.layers()],
                result.best_prompt,
                case.prompt.len(),
                result.best_steps,
                case.generated.len(),
                result.best_generated,
                case.generated.len(),
                result.seconds / result.positions as f64
            );
            if options.layers {
                let gaps: Vec<String> =
                    result.stages.iter().map(|gap| format!("{gap:.0e}")).collect();
                println!("  {} stream by stage: {}", case.name, gaps.join(" "));
            }
            for disagreement in &result.disagreements {
                println!("  {} {}: {disagreement}", format.name(), case.name);
            }
        }
        let positions: usize = (0..cases.len()).map(|case| outcome(format, case).positions).sum();
        let seconds: f64 = (0..cases.len()).map(|case| outcome(format, case).seconds).sum();
        println!(
            "{}: {positions} positions in {seconds:.1} s, {:.3} s a position",
            format.name(),
            seconds / positions as f64
        );
    }
    if options.formats.contains(&Format::Binary64) && options.formats.contains(&Format::Binary32) {
        let mut gaps = Vec::new();
        let mut same = 0;
        for (number, case) in cases.iter().enumerate() {
            let (double, single) =
                (outcome(Format::Binary64, number), outcome(Format::Binary32, number));
            let prompt = case.prompt.len();
            // The prompt's positions, then every step: the first step is
            // the prompt's last position, counted again as the reference
            // counts it.
            let compared = (0..prompt).chain(prompt - 1..double.scores.len());
            for position in compared {
                let (ours, theirs) = (&single.scores[position], &double.scores[position]);
                gaps.push(largest_difference(ours, theirs));
                let narrowed: Vec<f32> = ours.iter().map(|&x| x as f32).collect();
                if argmax(&narrowed) == Some(best(theirs)) {
                    same += 1;
                }
            }
        }
        gaps.sort_by(f64::total_cmp);
        let median = if gaps.is_empty() {
            0.0
        } else if gaps.len() % 2 == 1 {
            gaps[gaps.len() / 2]
        } else {
            (gaps[gaps.len() / 2 - 1] + gaps[gaps.len() / 2]) / 2.0
        };
        println!(
            "binary32 against binary64 at {} positions: largest difference of a score, median {median:.3e}, largest {:.3e}, smallest {:.3e}; the same best token at {same}",
            gaps.len(),
            gaps.last().copied().unwrap_or(0.0),
            gaps.first().copied().unwrap_or(0.0)
        );
    }
    if let Some((peak, _)) = memory() {
        println!("peak resident memory {:.2} GB", gigabytes(peak));
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.as_slice() {
        [command, directory, reference, rest @ ..] if command == "compare" => {
            compare(directory, reference, rest)
        }
        _ => Err("usage: bitnet compare MODEL_DIRECTORY REFERENCE_DIRECTORY [--format binary64,binary32] [--threads N] [--threshold X] [--cases case-00,...] [--layers]".to_owned()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bitnet: {error}");
            ExitCode::FAILURE
        }
    }
}
