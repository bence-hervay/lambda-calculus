//! `compare`: the pass held against a reference's scores and streams,
//! case by case, in each format.

use std::time::Instant;

use lambda_emulate::bitnet::{BitNetForward, BitNetModel, Float, StreamStage, library};
use lambda_emulate::float::argmax;
use lambda_emulate::{Shape, TokenId};

use lambda_library::Floating;
use lambda_library::components::model::bitnet::Embedding;
use lambda_library::components::model::bitnet::classifier::{Classifier, ClassifyOptions};
use lambda_library::components::text::pipeline::Pipeline;

use crate::format::Format;
use crate::reading::{
    case_names, gigabytes, memory, read_ids, read_pipeline, read_prompt, read_rows, with_model,
};
use crate::threads::run_on_threads;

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
fn read_case(path: &str, name: String, shape: &Shape, pipeline: &Pipeline) -> Result<Case, String> {
    let (ids, generated) = read_ids(path)?;
    let prompt = read_prompt(path, pipeline)?;
    if prompt != ids {
        let at = prompt.iter().zip(&ids).take_while(|(ours, theirs)| ours == theirs).count();
        return Err(format!(
            "{path}/prompt.txt encodes to {} ids and ids.txt has {}; they part at position {at}",
            prompt.len(),
            ids.len()
        ));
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
pub fn best(scores: &[f64]) -> usize {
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
) -> Result<Outcome, String> {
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
            outcome.classified += usize::from(token == best(scores));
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

struct Options {
    formats: Vec<Format>,
    threads: usize,
    threshold: f64,
    cases: Option<Vec<String>>,
    layers: bool,
    classifier: bool,
}

fn options(arguments: &[String]) -> Result<Options, String> {
    let mut options = Options {
        formats: vec![Format::Binary64, Format::Binary32],
        threads: 1,
        threshold: 1e-9,
        cases: None,
        layers: false,
        classifier: false,
    };
    let mut arguments = arguments.iter();
    while let Some(option) = arguments.next() {
        if option == "--layers" {
            options.layers = true;
            continue;
        }
        if option == "--classifier" {
            options.classifier = true;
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

pub fn compare(directory: &str, reference: &str, arguments: &[String]) -> Result<(), String> {
    let options = options(arguments)?;
    let pipeline = read_pipeline(directory)?;
    with_model(directory, |model| {
        let shape = *model.shape();
        let cases = case_names(reference, options.cases.as_deref())?
            .into_iter()
            .map(|name| read_case(&format!("{reference}/{name}"), name, &shape, &pipeline))
            .collect::<Result<Vec<_>, _>>()?;
        println!(
            "the prompt.txt of each of the {} cases encodes to the ids of its ids.txt",
            cases.len()
        );
        report(model, &cases, &options)
    })
}

/// Runs every case in every format and prints what they give.
fn report(model: &BitNetModel<'_>, cases: &[Case], options: &Options) -> Result<(), String> {
    let shape = *model.shape();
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
    let outcome = |format: Format, case: usize| {
        let job = jobs.iter().position(|&job| job == (format, case)).expect("every job");
        &outcomes[job]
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
        if options.classifier {
            let mut counts: Vec<usize> = (0..cases.len())
                .flat_map(|case| outcome(format, case).candidates.iter().copied())
                .collect();
            counts.sort_unstable();
            let agreed: usize = (0..cases.len()).map(|case| outcome(format, case).classified).sum();
            let seconds: f64 = (0..cases.len()).map(|case| outcome(format, case).classifying).sum();
            let centile = |fraction: f64| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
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

/// The library's classifiers of `embedding` in binary64 and binary32,
/// with eight bits a weight and ten fractional bits.
fn classifiers(embedding: &Embedding) -> Result<(Classifier<53, 11>, Classifier<24, 8>), String> {
    let started = Instant::now();
    let double = Classifier::new(embedding, ClassifyOptions::DEFAULT);
    let single = Classifier::new(embedding, ClassifyOptions::DEFAULT);
    let classifiers =
        double.and_then(|double| Ok((double, single?))).map_err(|error| error.to_string())?;
    eprintln!("made the classifiers in {:.2?}", started.elapsed());
    Ok(classifiers)
}
