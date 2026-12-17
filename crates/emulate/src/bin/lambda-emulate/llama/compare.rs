//! `llama compare`: the float pass and the binary64 control against a
//! reference's scores.

use std::time::Instant;

use clap::Args;
use lambda_emulate::float::{DoubleForward, Rounding, argmax};
use lambda_emulate::{FloatForward, FloatModel, Mathematics, TokenId};
use lambda_term::option::named_option;

use super::reading::read_model;
use crate::failure::Failure;
use crate::files::{case_directories, read_ids, read_rows};
use lambda_emulate::validation::{Precision, RowsShape};

/// A pass the comparison runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pass {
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
pub enum Forward<'model> {
    Float(Box<FloatForward<'model>>),
    Double(Box<DoubleForward<'model>>),
}

impl<'model> Forward<'model> {
    pub fn new(model: &'model FloatModel, pass: Pass) -> Self {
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
    pub fn step(&mut self, token: TokenId, scores: &mut Vec<f64>) -> Result<(), Failure> {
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

/// A reference case: its ids and scores.
struct Case {
    name: String,
    prompt: Vec<TokenId>,
    generated: Vec<TokenId>,
    prompt_scores: Vec<Vec<f64>>,
    /// The scores in binary64, where the reference has them.
    steps_double: Option<Vec<Vec<f64>>>,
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

fn run_pass(model: &FloatModel, pass: Pass, cases: &[Case]) -> Result<Report, Failure> {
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
            if let Some(steps) = &case.steps_double {
                report.double.note(&scores, &steps[step], place);
            }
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

/// Compare the float pass and the binary64 control with a reference's scores
///
/// Reads every `case-*` directory of a reference: its `ids.txt` (the
/// prompt's ids, then the ids the reference generated), and its scores
/// before each generated token, `steps.f32` and, where it has it,
/// `steps.f64`, and at every position of the prompt, `prompt.f32`,
/// little-endian. It feeds the same ids to each pass named by `--pass`,
/// side by side on as many threads, and reports for each the largest
/// difference from the reference's scores, where it is, and whether the
/// pass's best token is the reference's at every step. The passes are the
/// float pass with each `Mathematics` and the binary64 control with each
/// `Rounding`: what separates them says where a difference comes from.
/// Each pass is also held against the binary64 control at every position.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a Llama's directory and a reference made by reference_logits.py (docs/models.md).\n\
                        Example: lambda-emulate llama compare models/SmolLM2-135M reference/SmolLM2-135M"
)]
pub struct Compare {
    /// The model's directory
    directory: String,
    /// The reference's directory of cases
    reference: String,
    /// The passes to run, between commas; all of them by default
    #[arg(long = "pass", value_delimiter = ',', default_values_t = Pass::ALL)]
    passes: Vec<Pass>,
}

impl Compare {
    /// Prints how far every pass is from the reference.
    pub fn run(&self) -> Result<(), Failure> {
        let (directory, reference, passes) =
            (self.directory.as_str(), self.reference.as_str(), self.passes.clone());
        let (model, _) = read_model(directory)?;
        let vocabulary = model.shape().vocabulary();
        let directories = case_directories(reference, None)?;
        let mut cases = Vec::with_capacity(directories.len());
        for (path, name) in directories {
            let (prompt, generated) = read_ids(&path)?;
            let steps = generated.len();
            cases.push(Case {
                prompt_scores: read_rows(
                    &path,
                    "prompt.f32",
                    RowsShape {
                        rows: prompt.len(),
                        columns: vocabulary,
                        precision: Precision::Single,
                    },
                )?,
                steps_double: if std::path::Path::new(&format!("{path}/steps.f64")).exists() {
                    Some(read_rows(
                        &path,
                        "steps.f64",
                        RowsShape {
                            rows: steps,
                            columns: vocabulary,
                            precision: Precision::Double,
                        },
                    )?)
                } else {
                    None
                },
                steps_single: read_rows(
                    &path,
                    "steps.f32",
                    RowsShape { rows: steps, columns: vocabulary, precision: Precision::Single },
                )?,
                name,
                prompt,
                generated,
            });
        }
        let largest = cases
            .iter()
            .flat_map(|case| case.steps_single.iter().flatten())
            .fold(0.0_f64, |largest, x| largest.max(x.abs()));
        println!(
            "{} cases, {} steps; the largest score of the reference is {largest:.3}",
            cases.len(),
            cases.iter().map(|case| case.generated.len()).sum::<usize>()
        );
        let reports: Vec<Result<Report, Failure>> = std::thread::scope(|scope| {
            let handles: Vec<_> = passes
                .iter()
                .map(|&pass| {
                    let (model, cases) = (&model, &cases);
                    scope.spawn(move || run_pass(model, pass, cases))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| Err(Failure::from("a pass panicked")))
                })
                .collect()
        });
        let reports: Vec<Report> = reports.into_iter().collect::<Result<_, _>>()?;
        println!(
            "| pass | from steps.f64 | where | from steps.f32 | from prompt.f32 | where | best token as the reference's | seconds |"
        );
        println!("|---|---|---|---|---|---|---|---|");
        let has_double = cases.iter().all(|case| case.steps_double.is_some());
        for (pass, report) in passes.iter().zip(&reports) {
            let double = if has_double {
                format!("{:.3e} | {}", report.double.largest, report.double.place)
            } else {
                "- | -".to_owned()
            };
            println!(
                "| {pass} | {double} | {:.3e} | {:.3e} | {} | {} of {} | {:.1} |",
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
}
