//! `llama widths`: the integer pass at several widths against the float
//! pass, on prose fed as given text and on a reference's cases.

use std::time::Instant;

use clap::Args;
use lambda_emulate::agreement::{Agreement, Comparer, TOP};
use lambda_emulate::integer::{IntegerForward, IntegerModel, Quantity};
use lambda_emulate::sampling::first_greatest;
use lambda_emulate::{FloatForward, FloatModel, TokenId};

use super::configuration::Configuration;
use super::reading::{read_model, read_prose};
use crate::failure::Failure;
use crate::files::{case_directories, read_ids};
use crate::threads::in_parallel;

/// The category of the positions of a case from its last prompt token on.
const STEPS: &str = "reference steps";

/// The category of the positions of a case before.
const PROMPTS: &str = "reference prompts";

/// A text both passes are fed, every position under a category.
struct Text {
    ids: Vec<TokenId>,
    /// The category of the positions before `first_step`.
    category: usize,
    /// Where a case's steps start; the length for prose.
    first_step: usize,
    /// The category from `first_step` on.
    step_category: usize,
}

impl Text {
    fn category(&self, position: usize) -> usize {
        if position < self.first_step { self.category } else { self.step_category }
    }
}

/// A case the integer pass continues greedily.
struct Case {
    prompt: Vec<TokenId>,
    generated: Vec<TokenId>,
}

/// Everything wide, the weights and activations wide, then the weights
/// narrowed alone, the activations alone, stories260K's widths, and the
/// choice measured for SmolLM2-135M and the default.
const CONFIGURATIONS: &str = "wide,w16a16,w12a16,w10a16,w8a16,w6a16,w16a10,w16a8,w16a6,w16a4,w9a8,stories260k,smollm2-135m,default";

/// The float pass's scores at every position of `text`.
fn float_scores(model: &FloatModel, text: &Text) -> Result<Vec<Vec<f32>>, String> {
    let mut forward = FloatForward::new(model);
    text.ids
        .iter()
        .map(|&token| forward.step(token).map(<[f32]>::to_vec).map_err(|error| error.to_string()))
        .collect()
}

/// The integer pass against the float pass's scores on `text`, a measure
/// a category.
fn integer_agreement(
    integer: &IntegerModel,
    text: &Text,
    float: &[Vec<f32>],
    categories: usize,
) -> Result<Vec<Agreement>, Failure> {
    let mut agreements = vec![Agreement::default(); categories];
    let mut forward = IntegerForward::new(integer);
    let mut comparer = Comparer::new();
    let logits = integer.options().logits;
    for (position, &token) in text.ids.iter().enumerate() {
        let scores = forward.step(token).map_err(|error| error.to_string())?;
        let next = text.ids.get(position + 1).copied();
        let agreement = &mut agreements[text.category(position)];
        comparer.compare(agreement, &float[position], scores, logits, next);
    }
    for agreement in &mut agreements {
        agreement.magnitudes = *forward.magnitudes();
    }
    Ok(agreements)
}

/// How many tokens the integer pass writes from `case`'s prompt, greedily,
/// as the reference's before the first that is not.
fn greedy_prefix(integer: &IntegerModel, case: &Case) -> Result<usize, Failure> {
    let mut forward = IntegerForward::new(integer);
    let fail = |error: lambda_emulate::integer::IntegerError| error.to_string();
    let (last, before) = case.prompt.split_last().ok_or("a case without a prompt")?;
    for &token in before {
        forward.step(token).map_err(fail)?;
    }
    let mut token = *last;
    for (written, &expected) in case.generated.iter().enumerate() {
        let best = first_greatest(forward.step(token).map_err(fail)?);
        if best != expected.index() {
            return Ok(written);
        }
        token = expected;
    }
    Ok(case.generated.len())
}

/// A percentage.
fn percent(part: f64) -> String {
    format!("{:.2}", 100.0 * part)
}

/// Hold integer forms of a Llama at several widths against its float pass
///
/// The float pass is run once over every text, the windows of `--prose`
/// and the cases of `--reference`, and its scores kept; then each
/// configuration is quantised and fed the same texts, and every position
/// compared: whether the two choose the same token, whether the float
/// pass's choice is among the integer pass's first five, how far apart the
/// distributions are and what each loses on the text. From each case's
/// prompt the integer pass also writes sixteen tokens of its own, greedily,
/// and the table says how many of them are the reference's before the
/// first that is not.
///
/// Prose is read as windows of ids, one a line: a category, an origin and
/// an offset, then the ids, separated by tabs.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: a Llama's directory, and prose or a reference made by reference_logits.py (docs/models.md).\n\
                        Example: lambda-emulate llama widths models/SmolLM2-135M --prose prose.tsv \
                        --reference reference/SmolLM2-135M"
)]
pub struct Widths {
    /// The model's directory
    directory: String,
    /// A file of windows of prose
    #[arg(long = "prose")]
    prose_path: Option<String>,
    /// A reference's directory of cases
    #[arg(long)]
    reference: Option<String>,
    /// The configurations, between commas: a base (`wide`, `default`,
    /// `stories260k`, `smollm2-135m`, or `wWaA` for weights of `W` bits and
    /// activations of `A`), each followed by any `+field=value`
    #[arg(long, default_value = CONFIGURATIONS)]
    configurations: String,
    /// How many configurations are measured at once; every core by default
    #[arg(long)]
    threads: Option<usize>,
    /// The most positions of a window fed
    #[arg(long, default_value_t = usize::MAX, hide_default_value = true)]
    positions: usize,
}

impl Widths {
    /// Prints the table of every configuration.
    pub fn run(&self) -> Result<(), Failure> {
        let (directory, prose_path, reference, configurations, positions) = (
            self.directory.as_str(),
            self.prose_path.clone(),
            self.reference.clone(),
            self.configurations.clone(),
            self.positions,
        );
        let threads = self
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
        let configurations: Vec<Configuration> =
            configurations.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let texts = self.texts(positions, prose_path.as_deref(), reference.as_deref())?;
        let (model, _) = read_model(directory)?;
        let started = Instant::now();
        let float: Vec<Vec<Vec<f32>>> = in_parallel(
            &texts.texts,
            |text| text.ids.len(),
            threads,
            |text| float_scores(&model, text),
        )
        .into_iter()
        .collect::<Result<_, _>>()?;
        let total: usize = texts.texts.iter().map(|text| text.ids.len()).sum();
        println!(
            "{} texts, {total} positions; the float pass took {:.1} s on {threads} threads",
            texts.texts.len(),
            started.elapsed().as_secs_f64()
        );
        for (index, name) in texts.categories.iter().enumerate() {
            let count: usize = texts
                .texts
                .iter()
                .map(|text| (0..text.ids.len()).filter(|&p| text.category(p) == index).count())
                .sum();
            println!("  {name}: {count} positions");
        }
        println!();
        let steps = texts.categories.iter().position(|name| name == STEPS);
        let quantities = [
            Quantity::Residual,
            Quantity::Root,
            Quantity::Normalised,
            Quantity::Query,
            Quantity::Key,
            Quantity::Value,
            Quantity::Score,
            Quantity::Attended,
            Quantity::Gate,
            Quantity::Up,
            Quantity::Hidden,
            Quantity::Logit,
        ];
        let mut header = format!(
            "| configuration | prose: same choice % | prose: float's in first {TOP} % | steps: same | steps: in first {TOP} | greedy: tokens before the first difference | prose: float loss | integer loss | divergence (nats) |"
        );
        for quantity in quantities {
            header.push_str(&format!(" {quantity} bits |"));
        }
        header.push_str(" seconds |");
        println!("{header}");
        println!("{}", "|---".repeat(10 + quantities.len()) + "|");
        let mut by_category = Vec::new();
        for configuration in &configurations {
            let row = (&model, &texts, float.as_slice(), threads);
            if let Some(measured) = configuration_row(configuration, row, &quantities, steps)? {
                by_category.push(measured);
            }
        }
        print_by_category(&texts.categories, by_category);
        Ok(())
    }

    /// The texts both passes are fed: the windows of the prose, cut to
    /// `positions`, and the reference's cases.
    fn texts(
        &self,
        positions: usize,
        prose_path: Option<&str>,
        reference: Option<&str>,
    ) -> Result<Texts, Failure> {
        let mut categories: Vec<String> = Vec::new();
        let mut category = |name: &str| {
            categories.iter().position(|known| known == name).unwrap_or_else(|| {
                categories.push(name.to_owned());
                categories.len() - 1
            })
        };
        let mut texts = Vec::new();
        let mut prose_categories = Vec::new();
        if let Some(path) = prose_path {
            for window in read_prose(path)? {
                let index = category(&window.category);
                if !prose_categories.contains(&index) {
                    prose_categories.push(index);
                }
                let mut ids = window.ids;
                ids.truncate(positions);
                let first_step = ids.len();
                texts.push(Text { ids, category: index, first_step, step_category: index });
            }
        }
        let mut cases = Vec::new();
        if let Some(reference) = reference {
            let (prompts, steps) = (category(PROMPTS), category(STEPS));
            for (path, _) in case_directories(reference, None)? {
                let (prompt, generated) = read_ids(&path)?;
                let mut ids = prompt.clone();
                ids.extend(generated.iter().take(generated.len().saturating_sub(1)));
                let first_step = prompt.len() - 1;
                texts.push(Text { ids, category: prompts, first_step, step_category: steps });
                cases.push(Case { prompt, generated });
            }
        }
        if texts.is_empty() {
            return Err(Failure::from("no texts: --prose or --reference"));
        }
        Ok(Texts { categories, texts, prose_categories, cases })
    }
}

/// The texts both passes are fed, the categories of their positions, and
/// the cases continued greedily.
struct Texts {
    categories: Vec<String>,
    texts: Vec<Text>,
    prose_categories: Vec<usize>,
    cases: Vec<Case>,
}

/// Measures `configuration` against the float pass's scores `float` and
/// prints its row; its agreements by category, unless it could not run.
fn configuration_row(
    configuration: &Configuration,
    (model, texts, float, threads): (&FloatModel, &Texts, &[Vec<Vec<f32>>], usize),
    quantities: &[Quantity],
    steps: Option<usize>,
) -> Result<Option<(String, Vec<Agreement>)>, Failure> {
    let started = Instant::now();
    let integer = IntegerModel::quantise(model, configuration.options())
        .map_err(|error| format!("{}: {error}", configuration.name()))?;
    let measured = in_parallel(
        &texts.texts.iter().zip(float).collect::<Vec<_>>(),
        |(text, _)| text.ids.len(),
        threads,
        |(text, float)| integer_agreement(&integer, text, float, texts.categories.len()),
    );
    let mut agreements = vec![Agreement::default(); texts.categories.len()];
    for text in measured {
        match text {
            Ok(text) => {
                for (sum, agreement) in agreements.iter_mut().zip(&text) {
                    *sum = sum.merged(agreement);
                }
            }
            Err(error) => {
                println!("| {} | {error} |", configuration.name());
                return Ok(None);
            }
        }
    }
    let greedy: Result<Vec<usize>, Failure> = in_parallel(
        &texts.cases,
        |case| case.prompt.len(),
        threads,
        |case| greedy_prefix(&integer, case),
    )
    .into_iter()
    .collect();
    let greedy = greedy?;
    let prose = texts
        .prose_categories
        .iter()
        .fold(Agreement::default(), |sum, &index| sum.merged(&agreements[index]));
    let all = agreements.iter().fold(Agreement::default(), |sum, a| sum.merged(a));
    let step = steps.map(|index| &agreements[index]);
    let (float_loss, integer_loss) = prose.mean_losses();
    let mut row = format!(
        "| {} | {} | {} | {} | {} | {} of {} | {float_loss:.4} | {integer_loss:.4} | {:.5} |",
        configuration.name(),
        percent(prose.same_choice_rate()),
        percent(prose.top_rate()),
        step.map_or("-".to_owned(), |s| format!("{} of {}", s.same_choice, s.positions)),
        step.map_or("-".to_owned(), |s| format!("{} of {}", s.float_choice_in_top, s.positions)),
        greedy.iter().sum::<usize>(),
        texts.cases.iter().map(|case| case.generated.len()).sum::<usize>(),
        prose.mean_divergence(),
    );
    for &quantity in quantities {
        row.push_str(&format!(" {} |", all.magnitudes.bits(quantity)));
    }
    row.push_str(&format!(" {:.0} |", started.elapsed().as_secs_f64()));
    println!("{row}");
    Ok(Some((configuration.name(), agreements)))
}

/// The table of every configuration's agreement in every category.
fn print_by_category(categories: &[String], by_category: Vec<(String, Vec<Agreement>)>) {
    println!();
    let mut header = "| configuration |".to_owned();
    for name in categories {
        header.push_str(&format!(" {name}: same % / first {TOP} % |"));
    }
    println!("{header}");
    println!("{}", "|---".repeat(1 + categories.len()) + "|");
    for (name, agreements) in by_category {
        let mut row = format!("| {name} |");
        for agreement in &agreements {
            row.push_str(&format!(
                " {} / {} |",
                percent(agreement.same_choice_rate()),
                percent(agreement.top_rate())
            ));
        }
        println!("{row}");
    }
}
