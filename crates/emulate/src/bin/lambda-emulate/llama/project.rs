//! `llama project`: what a token costs in beta-steps at chosen widths,
//! from the library's terms reduced on a sample of a real run's
//! applications.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use clap::Args;
use lambda_emulate::integer::{IntegerForward, IntegerModel};
use lambda_emulate::sampling::SplitMix64;
use lambda_emulate::{FloatModel, TokenId};
use lambda_library::Integer;
use lambda_library::StandardLibrary;
use lambda_library::components::model::llama::ModelForward;
use lambda_library::evaluation::{Application, Component, Observer, Output, Passed, Stage, Staged};
use lambda_reduce::Fuel;

use super::reading::{read_model, read_prose};
use super::widths::Configuration;
use crate::failure::{Failure, check_failed};

/// What the sample of one component found.
#[derive(Clone, Copy, Default)]
pub struct Tally {
    /// Applications at the positions measured.
    pub applications: u64,
    /// Of them, reduced.
    pub reduced: u64,
    /// Their beta-steps.
    beta_steps: f64,
    /// The sum of the squares of their beta-steps.
    squares: f64,
}

impl Tally {
    /// Counts an application, with its beta-steps if it was reduced.
    pub fn add(&mut self, beta_steps: Option<u64>) {
        self.applications += 1;
        if let Some(beta) = beta_steps {
            let beta = beta as f64;
            self.reduced += 1;
            self.beta_steps += beta;
            self.squares += beta * beta;
        }
    }

    /// The estimated beta-steps of all its applications, and the
    /// variance of the estimate.
    pub fn estimate(&self) -> (f64, f64) {
        if self.reduced == 0 {
            return (0.0, 0.0);
        }
        let reduced = self.reduced as f64;
        let mean = self.beta_steps / reduced;
        let variance = if self.reduced > 1 {
            (self.squares - reduced * mean * mean).max(0.0) / (reduced - 1.0)
        } else {
            0.0
        };
        let count = self.applications as f64;
        (count * mean, count * count * variance / reduced)
    }
}

/// Tallies every application at the positions measured.
struct Tallies<'a> {
    measuring: &'a Cell<bool>,
    by_name: BTreeMap<&'static str, Tally>,
}

impl Observer for Tallies<'_> {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        if !self.measuring.get() || application.stage == Stage::Descend {
            return;
        }
        let tally = self.by_name.entry(application.component.name).or_default();
        tally.add(application.reduction.map(|metrics| metrics.beta_steps));
    }
}

/// The groups the table reports, by the components in them.
const GROUPS: [(&str, &[&str]); 6] = [
    ("rows of products", &["integer_matrix_row_apply", "model_llama_rescale"]),
    ("attention", &["model_llama_attend"]),
    ("normalisations", &["model_llama_normalise"]),
    ("rotations", &["model_llama_rotate"]),
    ("residual sums", &["model_llama_residual"]),
    ("gated units", &["model_llama_gated"]),
];

/// What the sampled run of one configuration found.
struct Projection {
    tallies: BTreeMap<&'static str, Tally>,
    positions: u64,
    /// The entries of the rows of products at the positions measured.
    row_entries: u64,
    seconds: f64,
}

/// Runs `configuration` over `ids`, natively but for the last `measured`
/// positions, reducing a share `rate` of the rows and `vector_rate` of
/// every other application there.
fn project_one(
    model: &FloatModel,
    configuration: &Configuration,
    ids: &[TokenId],
    measured: usize,
    rate: f64,
    vector_rate: f64,
    seed: u64,
) -> Result<Projection, Failure> {
    let started = Instant::now();
    let name = configuration.name();
    let integer = IntegerModel::quantise(model, configuration.options())
        .map_err(|error| format!("{name}: {error}"))?;
    let weights = integer.model_weights().map_err(|error| format!("{name}: {error}"))?;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let measuring = Cell::new(false);
    let mut generator = SplitMix64::new(seed);
    let policy = |identity: &lambda_library::evaluation::ComponentIdentity| {
        if !measuring.get() {
            return Stage::Native;
        }
        let share = match identity.name {
            "model_llama_apply" => return Stage::Descend,
            "integer_matrix_row_apply" | "model_llama_rescale" => rate,
            _ => vector_rate,
        };
        if generator.next_unit() < share { Stage::Compare } else { Stage::Native }
    };
    let observer = Tallies { measuring: &measuring, by_name: BTreeMap::new() };
    let mut staged = Staged::with_observer(&mut library, policy, observer, Fuel::UNLIMITED);
    let mut forward = ModelForward::new(&weights);
    let mut check = IntegerForward::new(&integer);
    let first_measured = ids.len().saturating_sub(measured);
    let mut row_entries = 0;
    for (position, &token) in ids.iter().enumerate() {
        measuring.set(position >= first_measured);
        let logits = forward
            .step_with(&mut staged, token)
            .map_err(|error| format!("{name} at position {position}: {error:?}"))?;
        let expected = check.step(token).map_err(|error| format!("{name}: {error}"))?;
        let expected: Vec<Integer> = expected.iter().map(|&x| Integer::from(x)).collect();
        if logits != expected {
            return Err(check_failed!("{name} at position {position}: the logits differ"));
        }
        if measuring.get() {
            let shape = integer.shape();
            let (width, hidden) = (shape.width(), shape.hidden());
            let block = width * (2 * width + 2 * shape.key_value_width()) + 3 * width * hidden;
            row_entries += (shape.layers() * block + shape.vocabulary() * width) as u64;
        }
    }
    let tallies = staged.into_observer().by_name;
    Ok(Projection {
        tallies,
        positions: ids.len().min(measured) as u64,
        row_entries,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The row of the table for `configuration`.
fn row(configuration: &Configuration, result: Result<Projection, Failure>) -> String {
    let projection = match result {
        Ok(projection) => projection,
        Err(error) => return format!("| {} | {error} |", configuration.name()),
    };
    let per_token = |tally: &Tally| {
        let (total, variance) = tally.estimate();
        let positions = projection.positions.max(1) as f64;
        (total / positions, variance / (positions * positions))
    };
    let (mut total, mut variance) = (0.0, 0.0);
    let mut cells = String::new();
    let mut rows = 0.0;
    for (group, names) in GROUPS {
        let (mut sum, mut spread) = (0.0, 0.0);
        for name in names {
            if let Some(tally) = projection.tallies.get(name) {
                let (estimate, error) = per_token(tally);
                sum += estimate;
                spread += error;
            }
        }
        if group == "rows of products" {
            rows = sum;
        }
        total += sum;
        variance += spread;
        cells.push_str(&format!(" {} |", short(sum)));
    }
    let entries = projection.row_entries as f64 / projection.positions.max(1) as f64;
    let reduced: u64 = projection.tallies.values().map(|tally| tally.reduced).sum();
    format!(
        "| {} | {} | {} |{cells} {:.0} | {reduced} | {:.0} |",
        configuration.name(),
        short(total),
        short(variance.sqrt()),
        rows / entries.max(1.0),
        projection.seconds
    )
}

/// A count, short.
pub fn short(count: f64) -> String {
    format!("{count:.3e}")
}

/// Project what a token of a Llama costs in beta-steps at chosen widths
///
/// The integer model is made into the library's Llama and run by its
/// `ModelForward` through a staged evaluator, natively until the last
/// positions measured. There every product of a matrix and a vector is
/// descended into, and a share of its rows (the dot product and the
/// rescaling) and of every other application of the step (the
/// normalisations, the rotations, the heads' attention, the residual sums,
/// the gated units) is reduced as its term and compared with its native
/// definition. Each component's beta-steps a token are its applications a
/// token times the mean of its sample; their sum is the projection, with
/// the standard error of the sample. What the composition of a product
/// adds around its rows is not counted.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a Llama's directory and a file of windows of prose (docs/models.md).\n\
                        Example: lambda-emulate llama project models/SmolLM2-135M --prose prose.tsv \
                        --configurations w12a10"
)]
pub struct Project {
    /// The model's directory
    directory: String,
    /// A file of windows of prose, one a line: a category, an origin and an
    /// offset, then the ids, separated by tabs
    #[arg(long = "prose")]
    prose_path: String,
    /// The window of the file fed, from zero
    #[arg(long, default_value_t = 0)]
    window: usize,
    /// The configurations, between commas, as `widths` takes them
    #[arg(long, default_value = "w8a8")]
    configurations: String,
    /// How many positions of the window are fed
    #[arg(long, default_value_t = 16)]
    positions: usize,
    /// How many of the last positions are measured
    #[arg(long, default_value_t = 2)]
    measured: usize,
    /// The share of the rows of every product reduced
    #[arg(long, default_value_t = 0.001)]
    rate: f64,
    /// The share of every other application reduced
    #[arg(long, default_value_t = 0.05)]
    vector_rate: f64,
    /// The seed of the samples
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// How many configurations are measured at once
    #[arg(long, default_value_t = 1)]
    parallel: usize,
}

impl Project {
    /// Prints the projection of every configuration.
    pub fn run(&self) -> Result<(), Failure> {
        let Self {
            directory,
            prose_path,
            window,
            configurations,
            positions,
            measured,
            rate,
            vector_rate,
            seed,
            parallel,
        } = self;
        let (directory, window, positions, measured, rate, vector_rate, seed, parallel) = (
            directory.as_str(),
            *window,
            *positions,
            *measured,
            *rate,
            *vector_rate,
            *seed,
            *parallel,
        );
        let configurations: Vec<Configuration> =
            configurations.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let path = prose_path;
        let prose = read_prose(path)?;
        let text = prose.get(window).ok_or_else(|| format!("{path} has no window {window}"))?;
        let ids: Vec<TokenId> = text.ids.iter().copied().take(positions).collect();
        let (model, _) = read_model(directory)?;
        println!(
            "{} positions of a window of {}, the last {} measured; a share {rate} of the rows \
         and {vector_rate} of every other application reduced",
            ids.len(),
            text.category,
            measured.min(ids.len())
        );
        let mut header = "| configuration | beta-steps a token | ± |".to_owned();
        for (group, _) in GROUPS {
            header.push_str(&format!(" {group} |"));
        }
        header.push_str(" a product of the rows | reduced | seconds |");
        println!("{header}");
        println!("{}", "|---".repeat(6 + GROUPS.len()) + "|");
        // Each row as soon as its configuration is done, the next begun.
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..parallel.clamp(1, configurations.len().max(1)) {
                scope.spawn(|| {
                    loop {
                        let taken = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(configuration) = configurations.get(taken) else { break };
                        let result = project_one(
                            &model,
                            configuration,
                            &ids,
                            measured,
                            rate,
                            vector_rate,
                            seed,
                        );
                        println!("{}", row(configuration, result));
                    }
                });
            }
        });
        Ok(())
    }
}
