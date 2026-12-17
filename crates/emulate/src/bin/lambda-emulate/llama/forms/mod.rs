//! `llama forms`: what a token costs in beta-steps, part by part, with
//! every product of a matrix and a vector in a chosen form of the
//! library's accumulator. `--help` says how it is measured.

mod measure;
mod native;
mod request;

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use lambda_emulate::FloatModel;
use lambda_emulate::TokenId;
use lambda_emulate::integer::{IntegerModel, QuantiseOptions};
use lambda_emulate::memory::Bytes;
use lambda_emulate::sampling::SplitMix64;
use lambda_library::components::integer::accumulator::ProductForm;
use lambda_library::components::model::llama::components::Choose;
use lambda_library::components::model::llama::{ModelWeights, Shape};
use lambda_library::evaluation::Component;

use super::count::short;
use super::reading::{read_model, read_prose};
use crate::failure::{Failure, refused};
use crate::threads::in_parallel;
use measure::{Job, Measured, Peak, run_job};
use native::{NativeRun, matrix, native_run};
pub use request::Request;

/// The roles of a layer's matrices, in the order of the table.
const ROLES: [&str; 7] = ["query", "key", "value", "output", "gate", "up", "down"];

/// The parts other than products, by the components they are.
const PARTS: [(&str, &str); 6] = [
    ("normalisations", "model_llama_normalise"),
    ("rotations", "model_llama_rotate"),
    ("residual sums", "model_llama_residual"),
    ("gated units", "model_llama_gated"),
    ("embedding", "model_llama_embed"),
    ("attention", "model_llama_attend"),
];

/// Bytes, short.
fn bytes(count: f64) -> String {
    if count >= 1e9 { format!("{:.2} GB", count / 1e9) } else { format!("{:.1} MB", count / 1e6) }
}

/// The bytes a native integer of `bits` bits takes, compactly.
const fn entry_bytes(bits: u32) -> usize {
    if bits <= 8 {
        1
    } else if bits <= 16 {
        2
    } else {
        4
    }
}

pub fn forms(request: &Request) -> Result<(), Failure> {
    let (weights, options, ids) = read(request)?;
    let layers = weights.shape().layers();
    let run = native_run(&weights, &ids, request)?;
    println!("native run, the parts measured at the cache's lengths: {:.0} s", run.seconds);
    let (jobs, results) = products(request, &weights, &run)?;
    let last = *request.lengths.iter().max().unwrap_or(&1);
    let others = print_parts(request, &run, last);
    let name = request.configuration.name();
    for &form in &request.forms {
        print_form(form, &name, request, (&jobs, &results), (&run, layers, others));
    }
    print_memory(request, weights.shape(), options, &run, last);
    Ok(())
}

/// Reads the model and the window of prose, quantises the model and says
/// what it is: its weights, its options and the window's ids.
fn read(request: &Request) -> Result<(ModelWeights, QuantiseOptions, Vec<TokenId>), Failure> {
    let directory = request.directory.as_str();
    let prose = read_prose(&request.prose)?;
    let text = prose
        .get(request.window)
        .ok_or_else(|| format!("{} has no window {}", request.prose, request.window))?;
    let longest = request.lengths.iter().copied().max().unwrap_or(1).max(request.capture);
    if text.ids.len() < longest {
        return Err(refused!(
            "window {} has {} ids, not {longest}",
            request.window,
            text.ids.len()
        ));
    }
    let (model, _): (FloatModel, _) = read_model(directory)?;
    let name = request.configuration.name();
    let options = request.configuration.options();
    let integer =
        IntegerModel::quantise(&model, options).map_err(|error| format!("{name}: {error}"))?;
    drop(model);
    let weights = integer.model_weights().map_err(|error| format!("{name}: {error}"))?;
    let shape = weights.shape();
    let layers = shape.layers();
    println!(
        "{directory} at {name}: {layers} layers, width {}, hidden {}, {} heads of {} with {} of keys \
         and values, vocabulary {}; window {} of {} ({longest} positions)",
        shape.width(),
        shape.hidden(),
        shape.heads(),
        shape.head_width(),
        shape.key_value_heads(),
        shape.vocabulary(),
        request.window,
        text.category,
    );

    Ok((weights, options, text.ids.clone()))
}

/// The beta-steps a token of `name`'s applications at a cache of `length`
/// take, their variance, and how many there were and were reduced.
fn per_token(run: &NativeRun, name: &str, length: usize) -> (f64, f64, u64, u64) {
    run.tallies.get(&(name, length)).map_or((0.0, 0.0, 0, 0), |tally| {
        let (total, variance) = tally.estimate();
        (total, variance, tally.applications, tally.reduced)
    })
}

/// What measuring a product gave.
type Outcome = Result<Measured, Failure>;

/// Measures the products: of every role in the layers chosen, and of the
/// classifier, in every form; the jobs and what each gave.
fn products(
    request: &Request,
    weights: &ModelWeights,
    run: &NativeRun,
) -> Result<(Vec<Job>, Vec<Outcome>), Failure> {
    let layers = weights.shape().layers();
    let chosen: Vec<usize> = request
        .layers
        .clone()
        .unwrap_or_else(|| vec![0, layers / 2, layers - 1])
        .into_iter()
        .filter(|&layer| layer < layers)
        .collect();
    let mut generator = SplitMix64::new(request.seed ^ 0x5eed);
    let mut matrices = Vec::new();
    for &layer in &chosen {
        let held = &weights.layers()[layer];
        let roles =
            [&held.query, &held.key, &held.value, &held.output, &held.gate, &held.up, &held.down];
        for (role, matrix_held) in ROLES.iter().zip(roles) {
            matrices.push(matrix(matrix_held, role, Some(layer), usize::MAX, 0, &mut generator));
        }
    }
    matrices.push(matrix(
        weights.classifier(),
        "classifier",
        None,
        request.classifier_first,
        request.classifier_sample,
        &mut generator,
    ));
    let mut jobs = Vec::new();
    for matrix in matrices {
        let vector = run
            .inputs
            .iter()
            .find(|(name, _)| *name == matrix.name)
            .map(|(_, vector)| Arc::new(vector.clone()))
            .ok_or_else(|| format!("no input of {} was kept", matrix.name))?;
        let matrix = Arc::new(matrix);
        for &form in &request.forms {
            jobs.push(Job { matrix: Arc::clone(&matrix), vector: Arc::clone(&vector), form });
        }
    }
    let alone = request.parallel <= 1;
    let rescale_sample = request.rescale_sample;
    let started = Instant::now();
    let results = in_parallel(
        &jobs,
        |job| job.matrix.rows.len() * job.matrix.columns,
        request.parallel,
        |job| run_job(job, rescale_sample, alone),
    );
    println!("products: {:.0} s", started.elapsed().as_secs_f64());

    Ok((jobs, results))
}

/// The table of the parts that are not products, by the length of the
/// cache; the beta-steps a token of those whose cost does not grow with
/// it.
fn print_parts(request: &Request, run: &NativeRun, last: usize) -> f64 {
    let mut report = String::new();
    let _ =
        writeln!(report, "\n| part | applications a token | reduced | beta-steps a token | ± |");
    let _ = writeln!(report, "|---|---|---|---|---|");
    let mut others = 0.0;
    for (part, component) in PARTS {
        if component == "model_llama_attend" {
            for &length in &request.lengths {
                let (total, variance, applications, reduced) = per_token(run, component, length);
                let _ = writeln!(
                    report,
                    "| attention, cache of {length} | {applications} | {reduced} | {} | {} |",
                    short(total),
                    short(variance.sqrt())
                );
            }
            continue;
        }
        let (total, variance, applications, reduced) = per_token(run, component, last);
        others += total;
        let _ = writeln!(
            report,
            "| {part} | {applications} | {reduced} | {} | {} |",
            short(total),
            short(variance.sqrt())
        );
    }
    let (choice, _, _, _) = per_token(run, Choose::NAME, last);
    others += choice;
    let _ = writeln!(report, "| choice | 1 | 1 | {} | |", short(choice));
    print!("{report}");

    others
}

/// The table of the products in `form`, and what a token costs in it.
fn print_form(
    form: ProductForm,
    name: &str,
    request: &Request,
    (jobs, results): (&[Job], &[Outcome]),
    (run, layers, others): (&NativeRun, usize, f64),
) {
    let mut table = String::new();
    let _ = writeln!(table, "\n### {name}, products in the form `{form}`\n");
    let _ = writeln!(
        table,
        "| matrix | rows × columns | products a token | beta-steps a product | a weight | rescalings a product | beta-steps a token | measured |"
    );
    let _ = writeln!(table, "|---|---|---|---|---|---|---|---|");
    let (mut products, mut rescalings) = (0.0, 0.0);
    let (mut steps, mut seconds) = (0u64, 0.0);
    let mut peak = Peak::default();
    let mut resident: Option<Bytes> = None;
    let mut library_nodes = 0;
    for role in ROLES.iter().copied().chain(["classifier"]) {
        let measured: Vec<(&Job, &Measured)> = jobs
            .iter()
            .zip(results)
            .filter(|(job, _)| job.form == form && job.matrix.role == role)
            .filter_map(|(job, result)| result.as_ref().ok().map(|measured| (job, measured)))
            .collect();
        let failed: Vec<&Failure> = jobs
            .iter()
            .zip(results)
            .filter(|(job, _)| job.form == form && job.matrix.role == role)
            .filter_map(|(_, result)| result.as_ref().err())
            .collect();
        if let Some(error) = failed.first() {
            let _ = writeln!(table, "| {role} | {error} |");
        }
        let Some(&(first, _)) = measured.first() else { continue };
        let count = measured.len() as f64;
        let product =
            measured.iter().map(|(job, result)| result.product(&job.matrix)).sum::<f64>() / count;
        let rescale =
            measured.iter().map(|(job, result)| result.rescales(&job.matrix)).sum::<f64>() / count;
        for (_, result) in &measured {
            steps += result.rows.iter().sum::<u64>();
            seconds += result.seconds;
            peak.absorb(result.peak);
            library_nodes = library_nodes.max(result.library_nodes);
            if let Some(added) = result.resident {
                resident = Some(resident.unwrap_or_default().max(added));
            }
        }
        let per_token = if role == "classifier" { 1 } else { layers };
        let weights_count = (first.matrix.total_rows * first.matrix.columns) as f64;
        let how = if role == "classifier" {
            format!(
                "the first {} rows and {} of the other {}",
                first.matrix.first,
                first.matrix.rows.len() - first.matrix.first,
                first.matrix.total_rows - first.matrix.first
            )
        } else {
            let layers_measured: Vec<String> = measured
                .iter()
                .filter_map(|(job, _)| job.matrix.layer.map(|layer| layer.to_string()))
                .collect();
            format!("every row of layers {}", layers_measured.join(", "))
        };
        products += product * per_token as f64;
        rescalings += rescale * per_token as f64;
        let _ = writeln!(
            table,
            "| {role} | {} × {} | {per_token} | {} | {:.0} | {} | {} | {how} |",
            first.matrix.total_rows,
            first.matrix.columns,
            short(product),
            product / weights_count,
            short(rescale),
            short((product + rescale) * per_token as f64),
        );
    }
    let _ = writeln!(table);
    for &length in &request.lengths {
        let (attention, _, _, _) = per_token(run, "model_llama_attend", length);
        let _ = writeln!(
            table,
            "With a cache of {length}: {} beta-steps a token: products {}, rescalings {}, \
             attention {}, the rest {}.",
            short(products + rescalings + attention + others),
            short(products),
            short(rescalings),
            short(attention),
            short(others),
        );
    }
    let _ = writeln!(
        table,
        "Rows reduced: {} beta-steps in {seconds:.1} s of the threads' time, {:.1} beta-steps a \
         microsecond.",
        short(steps as f64),
        steps as f64 / (seconds * 1e6).max(1.0)
    );
    let _ = writeln!(
        table,
        "The largest session of a product: {} nodes, {} instructions, {} objects on the heap \
         (garbage included), {} roots, at least {}; the library's store, {} nodes{}.",
        peak.nodes,
        peak.instructions,
        peak.heap_objects,
        peak.root_entries,
        bytes(peak.bytes() as f64),
        library_nodes,
        resident.map_or_else(String::new, |added| format!(
            "; the resident memory a product added, alone: {}",
            bytes(added.0 as f64)
        )),
    );
    print!("{table}");
}

/// The memory the scheme takes besides the largest product's session: the
/// weights natively, and the cache natively and as terms.
fn print_memory(
    request: &Request,
    shape: &Shape,
    options: QuantiseOptions,
    run: &NativeRun,
    last: usize,
) {
    let layers = shape.layers();
    let width_bits = options.weight_bits;
    let weights_count: usize = 2 * shape.width() * shape.width()
        + 2 * shape.key_value_width() * shape.width()
        + 3 * shape.width() * shape.hidden();
    let classifier = shape.vocabulary() * shape.width();
    let native = layers * weights_count * entry_bytes(width_bits)
        + classifier * entry_bytes(options.classifier_bits)
        + shape.vocabulary() * shape.width() * 2;
    let caches = layers * shape.key_value_heads();
    let mut memory = String::new();
    let _ = writeln!(
        memory,
        "\nWeights natively and compactly, at {} bits ({} for the classifier) and the embedding at \
         two bytes an entry: {}.",
        width_bits,
        options.classifier_bits,
        bytes(native as f64)
    );
    for &length in &request.lengths {
        let native_cache = caches * 2 * length * shape.head_width() * 4;
        let scale = length as f64 / last as f64;
        let _ = writeln!(
            memory,
            "Cache of {length}: natively {}; as terms held by the session, about {} nodes ({} at \
             eight bytes a node, extrapolated linearly from one head's {} nodes at {last}).",
            bytes(native_cache as f64),
            short(run.cache_nodes as f64 * caches as f64 * scale),
            bytes(8.0 * run.cache_nodes as f64 * caches as f64 * scale),
            run.cache_nodes
        );
    }
    print!("{memory}");
}

impl Request {
    /// Prints what a token costs in each form.
    pub fn run(&self) -> Result<(), Failure> {
        forms(self)
    }
}
