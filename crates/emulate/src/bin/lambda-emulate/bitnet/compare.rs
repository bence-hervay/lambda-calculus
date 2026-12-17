//! `bitnet compare`: the pass held against a reference's scores and streams,
//! case by case, in each format.

use crate::seconds::seconds;
use std::time::Instant;

use clap::Args;
use lambda_emulate::bitnet::{BitNetForward, BitNetModel, Float, StreamStage, library};
use lambda_emulate::float::argmax;
use lambda_emulate::memory::Resident;
use lambda_emulate::sampling::first_greatest;
use lambda_emulate::{Shape, TokenId};

use lambda_library::Floating;
use lambda_library::components::model::bitnet::Embedding;
use lambda_library::components::model::bitnet::classifier::{Classifier, ClassifyOptions};
use lambda_library::components::text::pipeline::Pipeline;

use super::format::Format;
use super::reading::{read_ids, read_pipeline, read_prompt, with_model};
use crate::failure::{Failure, refused};
use crate::files::{case_directories, read_rows};
use crate::threads::run_on_threads;
use lambda_emulate::validation::{Precision, RowsShape};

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

/// The case of `path`: its prompt from `prompt.txt` through `pipeline`,
/// which must give the ids of the first line of `ids.txt`, and the rest
/// as the reference wrote it.
fn read_case(
    path: &str,
    name: String,
    shape: &Shape,
    pipeline: &Pipeline,
) -> Result<Case, Failure> {
    let (ids, generated) = read_ids(path)?;
    let prompt = read_prompt(path, pipeline)?;
    if prompt != ids {
        let at = prompt.iter().zip(&ids).take_while(|(ours, theirs)| ours == theirs).count();
        return Err(refused!(
            "{path}/prompt.txt encodes to {} ids and ids.txt has {}; they part at position {at}",
            prompt.len(),
            ids.len()
        ));
    }
    let vocabulary = shape.vocabulary();
    let stages = shape.layers() + 1;
    let hidden = read_rows(
        path,
        "hidden.f64",
        RowsShape {
            rows: stages * prompt.len(),
            columns: shape.width(),
            precision: Precision::Double,
        },
    )?;
    let hidden = hidden.chunks_exact(prompt.len()).map(<[Vec<f64>]>::to_vec).collect();
    Ok(Case {
        prompt_scores: read_rows(
            path,
            "prompt.f64",
            RowsShape { rows: prompt.len(), columns: vocabulary, precision: Precision::Double },
        )?,
        step_scores: read_rows(
            path,
            "steps.f64",
            RowsShape { rows: generated.len(), columns: vocabulary, precision: Precision::Double },
        )?,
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
    /// At how many positions the library's classifier gave the pass's best
    /// token, how many candidates it left at each, and the seconds it took.
    classified: usize,
    candidates: Vec<usize>,
    classifying: f64,
}

/// The library's classifier in a format, on the final normalised stream
/// as binary64: the best token and how many candidates the first pass left.
type Classify<'a> = &'a (dyn Fn(&[f64]) -> (usize, usize) + Sync);

fn run_case<F: Float>(
    model: &BitNetModel<'_>,
    case: &Case,
    classify: Option<Classify<'_>>,
) -> Result<Outcome, Failure> {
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
        classified: 0,
        candidates: Vec::new(),
        classifying: 0.0,
    };
    let mut normalised: Vec<f64> = Vec::new();
    let classified = |outcome: &mut Outcome, normalised: &[f64], scores: &[f64]| {
        if let Some(classify) = classify {
            let started = Instant::now();
            let (token, candidates) = classify(normalised);
            outcome.classifying += started.elapsed().as_secs_f64();
            outcome.classified += usize::from(token == first_greatest(scores));
            outcome.candidates.push(candidates);
        }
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
                if index == layers {
                    normalised = stream;
                }
            })
            .map_err(|error| error.to_string())?;
        let scores: Vec<f64> = scores.iter().map(|x| x.to_f64()).collect();
        classified(&mut outcome, &normalised, &scores);
        let theirs = &case.prompt_scores[position];
        outcome.prompt_largest = outcome.prompt_largest.max(largest_difference(&scores, theirs));
        if first_greatest(&scores) == first_greatest(theirs) {
            outcome.best_prompt += 1;
        } else {
            outcome.disagreements.push(format!(
                "prompt position {position}: {} where the reference has {}",
                first_greatest(&scores),
                first_greatest(theirs)
            ));
        }
        outcome.scores.push(scores);
    }
    for step in 0..case.generated.len() {
        if step > 0 {
            let scores = forward
                .step_observed(case.generated[step - 1], |stage, stream| {
                    if stage == StreamStage::Final {
                        normalised = stream.iter().map(|x| x.to_f64()).collect();
                    }
                })
                .map_err(|error| error.to_string())?;
            let scores: Vec<f64> = scores.iter().map(|x| x.to_f64()).collect();
            classified(&mut outcome, &normalised, &scores);
            outcome.scores.push(scores);
        }
        let scores = &outcome.scores[outcome.scores.len() - 1];
        let theirs = &case.step_scores[step];
        outcome.steps_largest = outcome.steps_largest.max(largest_difference(scores, theirs));
        if first_greatest(scores) == first_greatest(theirs) {
            outcome.best_steps += 1;
        } else {
            outcome.disagreements.push(format!(
                "step {step}: {} where the reference has {}",
                first_greatest(scores),
                first_greatest(theirs)
            ));
        }
        if first_greatest(scores) == case.generated[step].index() {
            outcome.best_generated += 1;
        }
    }
    outcome.positions = case.prompt.len() + case.generated.len() - 1;
    outcome.seconds = started.elapsed().as_secs_f64();
    Ok(outcome)
}

/// Hold a `BitNet`'s pass against a reference's scores and streams
///
/// Reads every `case-*` directory of the reference: `prompt.txt` (the
/// prompt's text, and a line's end after it), `ids.txt` (the prompt's ids
/// on the first line, which its text must encode to, and the ids generated
/// after it on the second), and, little-endian binary64, `prompt.f64` (the
/// scores of every token after each position of the prompt), `steps.f64`
/// (the scores before each generated id) and `hidden.f64` (the stream
/// after the embedding and after each layer, at every position of the
/// prompt). It feeds the same ids to the pass in each format and reports,
/// case by case: the largest difference of a score on the prompt and on
/// the steps; the first stream that differs by more than the threshold,
/// and with `--layers` the largest difference of each stream; at how many
/// positions the best token is the reference's; and the seconds a position
/// took. With both formats it holds binary32 against binary64 at every
/// position compared. The peak memory of the process is printed at the
/// end.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a BitNet's directory and a reference made by reference_logits.py (docs/models.md).\n\
                        Example: lambda-emulate bitnet compare models/bitnet-b1.58-2B-4T \
                        reference/bitnet-b1.58-2B-4T-binary64"
)]
pub struct Compare {
    /// The model's directory
    directory: String,
    /// The reference's directory of cases
    reference: String,
    /// The formats the pass runs in, between commas
    #[arg(long = "format", value_delimiter = ',', default_values_t = Format::ALL)]
    formats: Vec<Format>,
    /// How many cases run at once; one, so that a position's time is that
    /// of one core
    #[arg(long, default_value_t = 1, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    threads: usize,
    /// How far a stream may be from the reference's before it differs
    #[arg(long, default_value_t = 1e-9)]
    threshold: f64,
    /// The cases to run, by name between commas; all by default
    #[arg(long, value_delimiter = ',')]
    cases: Option<Vec<String>>,
    /// Report the largest difference of each stream: after the embedding,
    /// after each layer but the last, and the last normalised with the
    /// final gains, which is what the reference's last stream is
    #[arg(long)]
    layers: bool,
    /// Also run the library's classifier in two passes (eight bits a
    /// weight with a scale a row, ten fractional bits) on the final
    /// normalised stream at every position, natively, and report at how
    /// many it gave the pass's best token and how many candidates its
    /// first pass left
    #[arg(long)]
    classifier: bool,
}

impl Compare {
    /// Prints how far the pass is from the reference, case by case.
    pub fn run(&self) -> Result<(), Failure> {
        let options = self;
        let (directory, reference) = (self.directory.as_str(), self.reference.as_str());
        let pipeline = read_pipeline(directory)?;
        with_model(directory, |model| {
            let shape = *model.shape();
            let cases = case_directories(reference, options.cases.as_deref())?
                .into_iter()
                .map(|(path, name)| read_case(&path, name, &shape, &pipeline))
                .collect::<Result<Vec<_>, _>>()?;
            println!(
                "the prompt.txt of each of the {} cases encodes to the ids of its ids.txt",
                cases.len()
            );
            report(model, &cases, options)
        })
    }
}

/// What every case gave in every format.
struct Outcomes {
    jobs: Vec<(Format, usize)>,
    outcomes: Vec<Outcome>,
}

impl Outcomes {
    /// What case `case` gave in `format`.
    fn of(&self, format: Format, case: usize) -> &Outcome {
        let job = self.jobs.iter().position(|&job| job == (format, case)).expect("every job");
        &self.outcomes[job]
    }
}

/// Runs every case in every format and prints what they give.
fn report(model: &BitNetModel<'_>, cases: &[Case], options: &Compare) -> Result<(), Failure> {
    let outcomes = run_cases(model, cases, options)?;
    for &format in &options.formats {
        print_format(format, cases, &outcomes, options, model.shape().layers());
    }
    if options.formats.contains(&Format::Binary64) && options.formats.contains(&Format::Binary32) {
        print_formats_compared(cases, &outcomes);
    }
    if let Some(memory) = Resident::read() {
        println!("peak resident memory {:.2} GB", memory.peak.gigabytes());
    }
    Ok(())
}

/// Runs every case in every format of `options`, on its threads.
fn run_cases(
    model: &BitNetModel<'_>,
    cases: &[Case],
    options: &Compare,
) -> Result<Outcomes, Failure> {
    let jobs: Vec<(Format, usize)> = options
        .formats
        .iter()
        .flat_map(|&format| (0..cases.len()).map(move |case| (format, case)))
        .collect();
    let made = options
        .classifier
        .then(|| {
            let embedding = library::embedding(model);
            classifiers(&embedding).map(|classifiers| (embedding, classifiers))
        })
        .transpose()?;
    let double = |stream: &[f64]| {
        let (embedding, (classifier, _)) = made.as_ref().expect("made with --classifier");
        let stream: Vec<Floating<53, 11>> = stream.iter().map(|&x| Floating::from_f64(x)).collect();
        let classification = classifier.classify(embedding, &stream);
        (classification.token, classification.candidates.len())
    };
    let single = |stream: &[f64]| {
        let (embedding, (_, classifier)) = made.as_ref().expect("made with --classifier");
        let stream: Vec<Floating<24, 8>> =
            stream.iter().map(|&x| Floating::<53, 11>::from_f64(x).convert()).collect();
        let classification = classifier.classify(embedding, &stream);
        (classification.token, classification.candidates.len())
    };
    let outcomes = run_on_threads(jobs.len(), options.threads, |job| {
        let (format, case) = jobs[job];
        match format {
            Format::Binary64 => {
                run_case::<f64>(model, &cases[case], options.classifier.then_some(&double))
            }
            Format::Binary32 => {
                run_case::<f32>(model, &cases[case], options.classifier.then_some(&single))
            }
        }
    })
    .into_iter()
    .collect::<Result<Vec<_>, _>>()?;
    Ok(Outcomes { jobs, outcomes })
}

/// The table of `format`: every case's gaps from the reference and best
/// tokens, the classifier's candidates if it ran, and the time taken.
fn print_format(
    format: Format,
    cases: &[Case],
    outcomes: &Outcomes,
    options: &Compare,
    layers: usize,
) {
    println!("{}:", format.name());
    println!(
        "| case | positions | prompt, largest | steps, largest | first stream over {:.0e} | final stream | best as the reference's, prompt | steps | generated | seconds a position |",
        options.threshold
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for (number, case) in cases.iter().enumerate() {
        let result = outcomes.of(format, number);
        let first = result.stages.iter().position(|&gap| gap > options.threshold).map_or(
            "none".to_owned(),
            |stage| match stage {
                0 => "embedding".to_owned(),
                stage if stage == layers => "final".to_owned(),
                stage => format!("layer {}", stage - 1),
            },
        );
        println!(
            "| {} | {} | {:.3e} | {:.3e} | {first} | {:.3e} | {} of {} | {} of {} | {} of {} | {:.3} |",
            case.name,
            result.positions,
            result.prompt_largest,
            result.steps_largest,
            result.stages[layers],
            result.best_prompt,
            case.prompt.len(),
            result.best_steps,
            case.generated.len(),
            result.best_generated,
            case.generated.len(),
            result.seconds / result.positions as f64
        );
        if options.layers {
            let gaps: Vec<String> = result.stages.iter().map(|gap| format!("{gap:.0e}")).collect();
            println!("  {} stream by stage: {}", case.name, gaps.join(" "));
        }
        for disagreement in &result.disagreements {
            println!("  {} {}: {disagreement}", format.name(), case.name);
        }
    }
    if options.classifier {
        let mut counts: Vec<usize> = (0..cases.len())
            .flat_map(|case| outcomes.of(format, case).candidates.iter().copied())
            .collect();
        counts.sort_unstable();
        let agreed: usize = (0..cases.len()).map(|case| outcomes.of(format, case).classified).sum();
        let seconds: f64 = (0..cases.len()).map(|case| outcomes.of(format, case).classifying).sum();
        let centile = |fraction: f64| {
            let at = ((counts.len().saturating_sub(1)) as f64 * fraction).round() as usize;
            counts.get(at).copied().unwrap_or(0)
        };
        println!(
            "{}: the library's classifier gives the pass's best token at {agreed} of {} positions; candidates median {}, 90th centile {}, largest {}; {:.3} s a position",
            format.name(),
            counts.len(),
            centile(0.5),
            centile(0.9),
            counts.last().copied().unwrap_or(0),
            seconds / counts.len().max(1) as f64
        );
    }
    let positions: usize = (0..cases.len()).map(|case| outcomes.of(format, case).positions).sum();
    let seconds: f64 = (0..cases.len()).map(|case| outcomes.of(format, case).seconds).sum();
    println!(
        "{}: {positions} positions in {seconds:.1} s, {:.3} s a position",
        format.name(),
        seconds / positions as f64
    );
}

/// How far binary32's scores are from binary64's at every position, and
/// how often the two choose the same best token.
fn print_formats_compared(cases: &[Case], outcomes: &Outcomes) {
    let mut gaps = Vec::new();
    let mut same = 0;
    for (number, case) in cases.iter().enumerate() {
        let (double, single) =
            (outcomes.of(Format::Binary64, number), outcomes.of(Format::Binary32, number));
        let prompt = case.prompt.len();
        // The prompt's positions, then every step: the first step is
        // the prompt's last position, counted again as the reference
        // counts it.
        let compared = (0..prompt).chain(prompt - 1..double.scores.len());
        for position in compared {
            let (ours, theirs) = (&single.scores[position], &double.scores[position]);
            gaps.push(largest_difference(ours, theirs));
            let narrowed: Vec<f32> = ours.iter().map(|&x| x as f32).collect();
            if argmax(&narrowed) == Some(first_greatest(theirs)) {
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

/// The library's classifiers of `embedding` in binary64 and binary32,
/// with eight bits a weight and ten fractional bits.
fn classifiers(embedding: &Embedding) -> Result<(Classifier<53, 11>, Classifier<24, 8>), Failure> {
    let started = Instant::now();
    let double = Classifier::new(embedding, ClassifyOptions::DEFAULT);
    let single = Classifier::new(embedding, ClassifyOptions::DEFAULT);
    let classifiers =
        double.and_then(|double| Ok((double, single?))).map_err(|error| error.to_string())?;
    eprintln!("made the classifiers in {}", seconds(started.elapsed()));
    Ok(classifiers)
}
