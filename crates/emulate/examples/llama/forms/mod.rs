//! `forms`: what a token costs in beta-steps, part by part, with every
//! product of a matrix and a vector in a chosen form of the library's
//! accumulator, as a real run is to make it: every row of a weight matrix
//! entered for its application alone and let go after it
//! ([`Lifetime::Application`]), and the vector prepared once a product by
//! the form's preparation ([`PreparedBy`]), the first row forcing what it
//! needs of the preparation and the rest finding it forced.
//!
//! The integer model is made into the library's Llama and run natively
//! over the positions of a window of prose. At the positions whose
//! attention is measured, the step runs through a staged evaluator that
//! reduces a share of the heads' attention, with its cache as long as the
//! position, and of the normalisations, rotations, residual sums, gated
//! units and the embedding, each as its term, compared with its native
//! definition; at the last of them, the choice of a token from the
//! logits too. At one position the input of every product is kept.
//!
//! Each product of the layers chosen is then made again on its own, once
//! a form, from the matrix's real rows and the vector it had: every row
//! reduced as the form's row on the prepared vector, and a sample of the
//! rescalings after it. The classifier, whose rows are the vocabulary,
//! has its first rows reduced in order (they build what the preparation
//! keeps) and a sample of the rest after them. A product's beta-steps are
//! those of its rows, the preparation's included, which is what the
//! product's term takes less its two maps and the applications of each
//! row. The layers not measured are taken at the mean of those measured.

use std::any::Any;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use lambda_emulate::integer::IntegerModel;
use lambda_emulate::sampling::SplitMix64;
use lambda_emulate::{FloatModel, TokenId};
use lambda_library::components::integer::accumulator::ProductForm;
use lambda_library::components::model::llama::components::{Choose, Rescale};
use lambda_library::components::model::llama::{
    ModelForward, ModelWeights, Multiplier, WeightMatrix,
};
use lambda_library::evaluation::{
    Application, ArgumentVisitor, Arguments as _, Component, ComponentIdentity, Evaluator, Held,
    HeldName, HeldTerm, Kept, Lifetime, Observer, Output, Passed, Preparation, PreparedBy,
    PreparedValue, Shared, SharedValue, Stage, Staged, TermCell,
};
use lambda_library::typed::{List, Signed};
use lambda_library::{Encoding, Integer, LookupRow, StandardLibrary, TermType, TernaryRow};
use lambda_reduce::Fuel;
use lambda_term::TermStore;

use crate::project::Tally;
use crate::reading::{read_model, read_prose};
use crate::widths::{Configuration, in_parallel};

/// The preparation of a vector and the row on it of one form, as
/// components, the row passed in the form's encoding `$weights`: the row's
/// native definition is the dot product.
macro_rules! form {
    ($preparation:ident, $row:ident, $form:expr, $weights:ty) => {
        /// The preparation of a vector for the rows of the form.
        struct $preparation;

        impl Preparation for $preparation {
            const NAME: &'static str = $form.preparation();
            type Input = List<Signed>;
        }

        /// A row of the form on a vector it prepared: their dot product.
        struct $row;

        impl Component for $row {
            const NAME: &'static str = $form.row();
            type Arguments = (Shared<$weights>, PreparedBy<$preparation>);
            type Result = Signed;

            fn native<E: Evaluator>(
                _: &mut E,
                (row, vector): Passed<'_, Self>,
            ) -> Result<Integer, E::Error> {
                Ok(row.value().iter().zip(vector.value()).map(|(w, x)| w * x).sum())
            }
        }
    };
}

form!(CompiledPreparation, CompiledRow, ProductForm::Rows, List<Signed>);
form!(TabledPreparation, TabledRow, ProductForm::Tabled, List<Signed>);
form!(DigitPreparation, DigitRow, ProductForm::Digits, List<Signed>);
form!(MultiplierPreparation, MultiplierRow, ProductForm::Multipliers, List<Signed>);
form!(LookupPreparation, LookupRowOnTables, ProductForm::Lookup, LookupRow<3, 2>);
form!(WidePreparation, WideRowOnTables, ProductForm::LookupWide, LookupRow<3, 3>);
form!(TernaryPreparation, TernaryRowOnTables, ProductForm::Ternary, TernaryRow<4>);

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

/// What a matrix holds that its products read: the rows measured, where
/// they are, and how many the matrix has.
struct Matrix {
    /// `layer 3 query`, or `classifier`.
    name: String,
    /// The role, or `classifier`.
    role: &'static str,
    /// The layer, if not the classifier.
    layer: Option<usize>,
    rows: Vec<Vec<Integer>>,
    multipliers: Vec<Multiplier>,
    /// The rows of the whole matrix.
    total_rows: usize,
    columns: usize,
    /// How many of `rows` are its first rows, in order; the rest are a
    /// sample of the others.
    first: usize,
}

/// One product to measure: a matrix, the vector it had, a form.
struct Job {
    matrix: Arc<Matrix>,
    vector: Arc<Vec<Integer>>,
    form: ProductForm,
}

/// The largest a session was, in its own units.
#[derive(Clone, Copy, Default, Debug)]
struct Peak {
    nodes: usize,
    instructions: usize,
    heap_objects: usize,
    root_entries: usize,
}

impl Peak {
    fn absorb(&mut self, other: Self) {
        self.nodes = self.nodes.max(other.nodes);
        self.instructions = self.instructions.max(other.instructions);
        self.heap_objects = self.heap_objects.max(other.heap_objects);
        self.root_entries = self.root_entries.max(other.root_entries);
    }

    /// Its bytes, at the sizes the store and the machine pin: a node is
    /// eight bytes, an instruction twelve, an object on the heap at least
    /// eight. A lower bound: tables and the allocator's slack are left out.
    fn bytes(self) -> usize {
        8 * self.nodes + 12 * self.instructions + 8 * self.heap_objects
    }
}

/// What one product cost.
struct Measured {
    /// Every row's beta-steps, in the order of the matrix's rows.
    rows: Vec<u64>,
    /// The rescalings' beta-steps.
    rescales: Vec<u64>,
    peak: Peak,
    /// The resident memory the product added, in kilobytes, when measured
    /// alone in the process.
    resident: Option<u64>,
    /// The time the rows took.
    seconds: f64,
    /// The nodes of the library's store after the product.
    library_nodes: usize,
}

impl Measured {
    /// The beta-steps of the whole product's rows: those measured in
    /// order, and the rest at the mean of the sample.
    fn product(&self, matrix: &Matrix) -> f64 {
        let first: u64 = self.rows[..matrix.first].iter().sum();
        let sample = &self.rows[matrix.first..];
        let rest = (matrix.total_rows - matrix.first) as f64;
        if sample.is_empty() {
            return first as f64;
        }
        first as f64 + rest * sample.iter().sum::<u64>() as f64 / sample.len() as f64
    }

    /// The beta-steps of all the product's rescalings.
    fn rescales(&self, matrix: &Matrix) -> f64 {
        if self.rescales.is_empty() {
            return 0.0;
        }
        let mean = self.rescales.iter().sum::<u64>() as f64 / self.rescales.len() as f64;
        mean * matrix.total_rows as f64
    }
}

/// Counts the beta-steps of the rows and the rescalings reduced.
struct Costs {
    row: &'static str,
    rows: Vec<u64>,
    rescales: Vec<u64>,
}

impl Observer for Costs {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        let Some(metrics) = application.reduction else { return };
        if application.component.name == self.row {
            self.rows.push(metrics.beta_steps);
        } else if application.component.name == Rescale::NAME {
            self.rescales.push(metrics.beta_steps);
        }
    }
}

/// A line of `/proc/self/status`, in kilobytes.
fn status_kilobytes(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with(field))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// Sets the process's peak resident memory back to what it holds now.
fn reset_peak() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// One product of `job`'s matrix and vector in the form whose row is `R`,
/// on rows in the encoding `W`.
fn measure<R, P, W>(job: &Job, rescale_sample: usize, alone: bool) -> Result<Measured, String>
where
    P: Preparation<Input = List<Signed>>,
    W: Encoding<Value = Vec<Integer>>,
    R: Component<Arguments = (Shared<W>, PreparedBy<P>), Result = Signed>,
{
    let matrix = &job.matrix;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let held = Held::with_lifetime(
        HeldName::new(&matrix.name),
        matrix.rows.clone(),
        Lifetime::Application,
    );
    let costs = Costs { row: R::NAME, rows: Vec::new(), rescales: Vec::new() };
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let mut staged = Staged::with_observer(&mut library, compare, costs, Fuel::UNLIMITED);
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let vector = PreparedValue::new(SharedValue::new(&*job.vector, &value), &prepared);
    let tracked = alone && reset_peak();
    let before = status_kilobytes("VmRSS:");
    let mut peak = Peak::default();
    let mut dots = Vec::with_capacity(matrix.rows.len());
    let started = Instant::now();
    for row in 0..matrix.rows.len() {
        let weights = held.row(row);
        let dot = staged
            .apply::<R>((weights.shared(), vector))
            .map_err(|error| format!("{} row {row}: {error:?}", matrix.name))?;
        dots.push(dot);
        let size = staged.session_size();
        peak.absorb(Peak {
            nodes: size.nodes,
            instructions: size.instructions,
            heap_objects: size.heap_objects,
            root_entries: size.root_entries,
        });
    }
    let seconds = started.elapsed().as_secs_f64();
    let resident = match (tracked, before, status_kilobytes("VmHWM:")) {
        (true, Some(before), Some(peak)) => Some(peak.saturating_sub(before)),
        _ => None,
    };
    for (dot, multiplier) in dots.iter().zip(&matrix.multipliers).take(rescale_sample) {
        staged
            .apply::<Rescale>((dot, multiplier))
            .map_err(|error| format!("{} rescale: {error:?}", matrix.name))?;
    }
    staged.finish_step();
    let costs = staged.into_observer();
    if costs.rows.len() != matrix.rows.len() {
        return Err(format!(
            "{}: {} rows reduced of {}",
            matrix.name,
            costs.rows.len(),
            dots.len()
        ));
    }
    let library_nodes = library.store().len();
    Ok(Measured {
        rows: costs.rows,
        rescales: costs.rescales,
        peak,
        resident,
        seconds,
        library_nodes,
    })
}

/// One product of `job` in its form.
fn run_job(job: &Job, rescale_sample: usize, alone: bool) -> Result<Measured, String> {
    type Lists = List<Signed>;
    let (sample, alone) = (rescale_sample, alone);
    match job.form {
        ProductForm::Rows => measure::<CompiledRow, CompiledPreparation, Lists>(job, sample, alone),
        ProductForm::Tabled => measure::<TabledRow, TabledPreparation, Lists>(job, sample, alone),
        ProductForm::Digits => measure::<DigitRow, DigitPreparation, Lists>(job, sample, alone),
        ProductForm::Multipliers => {
            measure::<MultiplierRow, MultiplierPreparation, Lists>(job, sample, alone)
        }
        ProductForm::Lookup => holds(job).and_then(|()| {
            measure::<LookupRowOnTables, LookupPreparation, LookupRow<3, 2>>(job, sample, alone)
        }),
        ProductForm::LookupWide => holds(job).and_then(|()| {
            measure::<WideRowOnTables, WidePreparation, LookupRow<3, 3>>(job, sample, alone)
        }),
        ProductForm::Ternary => holds(job).and_then(|()| {
            measure::<TernaryRowOnTables, TernaryPreparation, TernaryRow<4>>(job, sample, alone)
        }),
        ProductForm::Plain => Err("the plain form prepares no vector".to_owned()),
    }
}

/// Whether the form of `job` holds every weight of its matrix.
fn holds(job: &Job) -> Result<(), String> {
    let maximum = job.form.maximum_weight().unwrap_or_default();
    let widest = job.matrix.rows.iter().flatten().map(Integer::magnitude).max();
    match widest {
        Some(widest) if widest > maximum => Err(format!(
            "a weight of {widest}, wider than the {maximum} the {} form holds",
            job.form
        )),
        _ => Ok(()),
    }
}

/// What the visitor of a product's arguments found: the matrix's name and
/// the vector.
#[derive(Default)]
struct Inputs {
    matrix: Option<String>,
    vector: Option<Vec<Integer>>,
}

impl ArgumentVisitor for Inputs {
    fn value<M: Encoding>(&mut self, value: &M::Value) {
        if let Some(vector) = (value as &dyn Any).downcast_ref::<Vec<Integer>>() {
            self.vector = Some(vector.clone());
        }
    }

    fn held<M: Encoding>(&mut self, held: &Held<M::Value>) {
        self.matrix = Some(held.name().as_str().to_owned());
    }

    fn kept<M: Encoding>(&mut self, _: &Kept<M::Value>) {}

    fn built<V, T: TermType>(&mut self, _: &HeldTerm<V, T>) {}

    fn shared<M: Encoding>(&mut self, _: &SharedValue<'_, M::Value>) {}

    fn applied<M: Encoding>(&mut self, _: &'static str, _: &SharedValue<'_, M::Value>) {}
}

/// Tallies the parts at the positions measured, and keeps the inputs of
/// the products at one of them.
struct Watch<'a> {
    /// The length of the cache at the step, if it is measured.
    measuring: &'a Cell<Option<usize>>,
    capturing: &'a Cell<bool>,
    tallies: BTreeMap<(&'static str, usize), Tally>,
    inputs: Vec<(String, Vec<Integer>)>,
}

impl Observer for Watch<'_> {
    fn entered<C: Component>(&mut self, _: &Application, arguments: &Passed<'_, C>) {
        if self.capturing.get() && C::NAME == "model_llama_apply" {
            let mut inputs = Inputs::default();
            C::Arguments::visit(arguments, &mut inputs);
            if let (Some(matrix), Some(vector)) = (inputs.matrix, inputs.vector) {
                self.inputs.push((matrix, vector));
            }
        }
    }

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        let Some(length) = self.measuring.get() else { return };
        let name = application.component.name;
        if !PARTS.iter().any(|&(_, part)| part == name) && name != Choose::NAME {
            return;
        }
        let tally = self.tallies.entry((name, length)).or_default();
        tally.add(application.reduction.map(|metrics| metrics.beta_steps));
    }
}

/// The rows of `held` to measure: all of them, or the first `first` and
/// a sample of `sample` of the rest, in order.
fn matrix(
    held: &Held<WeightMatrix>,
    role: &'static str,
    layer: Option<usize>,
    first: usize,
    sample: usize,
    generator: &mut SplitMix64,
) -> Matrix {
    let whole = held.value();
    let total_rows = whole.rows();
    let mut chosen: Vec<usize> = (0..total_rows.min(first)).collect();
    let first = chosen.len();
    if total_rows > first {
        let share = sample as f64 / (total_rows - first) as f64;
        chosen.extend((first..total_rows).filter(|_| generator.next_unit() < share));
    }
    Matrix {
        name: held.name().as_str().to_owned(),
        role,
        layer,
        rows: chosen.iter().map(|&row| whole.row(row).integers()).collect(),
        multipliers: chosen.iter().map(|&row| whole.multiplier(row).clone()).collect(),
        total_rows,
        columns: whole.columns(),
        first,
    }
}

/// The options of the command.
struct Request {
    prose: String,
    window: usize,
    configuration: Configuration,
    lengths: Vec<usize>,
    capture: usize,
    layers: Option<Vec<usize>>,
    forms: Vec<ProductForm>,
    classifier_first: usize,
    classifier_sample: usize,
    rescale_sample: usize,
    attention_rate: f64,
    vector_rate: f64,
    parallel: usize,
    seed: u64,
}

impl Request {
    fn parse(options: &[String]) -> Result<Self, String> {
        let mut request = Self {
            prose: String::new(),
            window: 0,
            configuration: "default".parse()?,
            lengths: vec![1, 64, 256],
            capture: 64,
            layers: None,
            forms: vec![ProductForm::Digits, ProductForm::Multipliers, ProductForm::Lookup],
            classifier_first: 2048,
            classifier_sample: 512,
            rescale_sample: 32,
            attention_rate: 0.1,
            vector_rate: 0.2,
            parallel: 1,
            seed: 1,
        };
        let counts = |value: &str| -> Result<Vec<usize>, String> {
            value
                .split(',')
                .map(|count| count.parse().map_err(|_| format!("`{count}` is no count")))
                .collect()
        };
        let mut options = options.iter();
        while let Some(option) = options.next() {
            let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
            let count = || value.parse::<usize>().map_err(|_| format!("`{value}` is no count"));
            let share = || value.parse::<f64>().map_err(|_| format!("`{value}` is no share"));
            match option.as_str() {
                "--prose" => request.prose.clone_from(value),
                "--window" => request.window = count()?,
                "--configuration" => request.configuration = value.parse()?,
                "--lengths" => request.lengths = counts(value)?,
                "--capture" => request.capture = count()?,
                "--layers" => request.layers = Some(counts(value)?),
                "--forms" => {
                    request.forms = value
                        .split(',')
                        .map(|form| form.parse().map_err(|error| format!("{error}")))
                        .collect::<Result<_, String>>()?;
                }
                "--classifier-first" => request.classifier_first = count()?,
                "--classifier-sample" => request.classifier_sample = count()?,
                "--rescale-sample" => request.rescale_sample = count()?,
                "--attention-rate" => request.attention_rate = share()?,
                "--vector-rate" => request.vector_rate = share()?,
                "--parallel" => request.parallel = count()?,
                "--seed" => request.seed = count()? as u64,
                _ => return Err(format!("`{option}` is not an option")),
            }
        }
        if request.prose.is_empty() {
            return Err("--prose FILE".to_owned());
        }
        if request.lengths.contains(&0) || request.capture == 0 {
            return Err("a cache of at least one position".to_owned());
        }
        Ok(request)
    }
}

/// What the native run found: the parts by the length of the cache, the
/// products' inputs, and the size of a head's cache as terms.
struct NativeRun {
    tallies: BTreeMap<(&'static str, usize), Tally>,
    inputs: Vec<(String, Vec<Integer>)>,
    /// The nodes of the keys and the values of one head's cache, as terms,
    /// at the longest cache.
    cache_nodes: usize,
    seconds: f64,
}

/// Runs the model natively over `ids`, through a staged evaluator at the
/// positions measured.
fn native_run(
    weights: &ModelWeights,
    ids: &[TokenId],
    request: &Request,
) -> Result<NativeRun, String> {
    let started = Instant::now();
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut forward = ModelForward::new(weights);
    let measuring = Cell::new(None);
    let capturing = Cell::new(false);
    let mut generator = SplitMix64::new(request.seed);
    let mut watch = Watch {
        measuring: &measuring,
        capturing: &capturing,
        tallies: BTreeMap::new(),
        inputs: Vec::new(),
    };
    let longest = request.lengths.iter().copied().max().unwrap_or(1).max(request.capture);
    for (position, &token) in ids.iter().enumerate().take(longest) {
        let length = position + 1;
        let measured = request.lengths.contains(&length);
        let captured = length == request.capture;
        if !measured && !captured {
            forward.step(token).map_err(|error| format!("at position {position}: {error}"))?;
            continue;
        }
        measuring.set(measured.then_some(length));
        capturing.set(captured);
        let (attention, vector) = (request.attention_rate, request.vector_rate);
        let policy = |identity: &ComponentIdentity| {
            if !measured {
                return Stage::Native;
            }
            let share = match identity.name {
                "model_llama_attend" => attention,
                "model_llama_choose" | "model_llama_embed" => 1.0,
                name if PARTS.iter().any(|&(_, part)| part == name) => vector,
                _ => return Stage::Native,
            };
            if generator.next_unit() < share { Stage::Compare } else { Stage::Native }
        };
        let mut staged = Staged::with_observer(&mut library, policy, watch, Fuel::UNLIMITED);
        let logits = forward
            .step_with(&mut staged, token)
            .map_err(|error| format!("at position {position}: {error:?}"))?;
        if measured && length == longest {
            staged.apply::<Choose>((&logits,)).map_err(|error| format!("choice: {error:?}"))?;
        }
        watch = staged.into_observer();
    }
    let cache = forward.cache(0, 0);
    let mut store = TermStore::new();
    let _ = <List<List<Signed>>>::encode(&cache.keys.entries().to_vec(), &mut store);
    let _ = <List<List<Signed>>>::encode(&cache.values.entries().to_vec(), &mut store);
    Ok(NativeRun {
        tallies: watch.tallies,
        inputs: watch.inputs,
        cache_nodes: store.len(),
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// A count, short.
fn short(count: f64) -> String {
    format!("{count:.3e}")
}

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

pub fn forms(directory: &str, options: &[String]) -> Result<(), String> {
    let request = Request::parse(options)?;
    let prose = read_prose(&request.prose)?;
    let text = prose
        .get(request.window)
        .ok_or_else(|| format!("{} has no window {}", request.prose, request.window))?;
    let longest = request.lengths.iter().copied().max().unwrap_or(1).max(request.capture);
    if text.ids.len() < longest {
        return Err(format!("window {} has {} ids, not {longest}", request.window, text.ids.len()));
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

    let run = native_run(&weights, &text.ids, &request)?;
    println!("native run, the parts measured at the cache's lengths: {:.0} s", run.seconds);

    // The products: the layers chosen, every role, and the classifier.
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

    // The parts that are not products, by the length of the cache.
    let per_token = |name: &str, length: usize| {
        run.tallies.get(&(name, length)).map_or((0.0, 0.0, 0, 0), |tally| {
            let (total, variance) = tally.estimate();
            (total, variance, tally.applications, tally.reduced)
        })
    };
    let last = *request.lengths.iter().max().unwrap_or(&1);
    let mut report = String::new();
    let _ =
        writeln!(report, "\n| part | applications a token | reduced | beta-steps a token | ± |");
    let _ = writeln!(report, "|---|---|---|---|---|");
    let mut others = 0.0;
    for (part, component) in PARTS {
        if component == "model_llama_attend" {
            for &length in &request.lengths {
                let (total, variance, applications, reduced) = per_token(component, length);
                let _ = writeln!(
                    report,
                    "| attention, cache of {length} | {applications} | {reduced} | {} | {} |",
                    short(total),
                    short(variance.sqrt())
                );
            }
            continue;
        }
        let (total, variance, applications, reduced) = per_token(component, last);
        others += total;
        let _ = writeln!(
            report,
            "| {part} | {applications} | {reduced} | {} | {} |",
            short(total),
            short(variance.sqrt())
        );
    }
    let (choice, _, _, _) = per_token(Choose::NAME, last);
    others += choice;
    let _ = writeln!(report, "| choice | 1 | 1 | {} | |", short(choice));
    print!("{report}");

    // The products, form by form.
    let width_bits = options.weight_bits;
    for &form in &request.forms {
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
        let mut resident: Option<u64> = None;
        let mut library_nodes = 0;
        for role in ROLES.iter().copied().chain(["classifier"]) {
            let measured: Vec<(&Job, &Measured)> = jobs
                .iter()
                .zip(&results)
                .filter(|(job, _)| job.form == form && job.matrix.role == role)
                .filter_map(|(job, result)| result.as_ref().ok().map(|measured| (job, measured)))
                .collect();
            let failed: Vec<&String> = jobs
                .iter()
                .zip(&results)
                .filter(|(job, _)| job.form == form && job.matrix.role == role)
                .filter_map(|(_, result)| result.as_ref().err())
                .collect();
            if let Some(error) = failed.first() {
                let _ = writeln!(table, "| {role} | {error} |");
            }
            let Some(&(first, _)) = measured.first() else { continue };
            let count = measured.len() as f64;
            let product =
                measured.iter().map(|(job, result)| result.product(&job.matrix)).sum::<f64>()
                    / count;
            let rescale =
                measured.iter().map(|(job, result)| result.rescales(&job.matrix)).sum::<f64>()
                    / count;
            for (_, result) in &measured {
                steps += result.rows.iter().sum::<u64>();
                seconds += result.seconds;
                peak.absorb(result.peak);
                library_nodes = library_nodes.max(result.library_nodes);
                if let Some(kilobytes) = result.resident {
                    resident = Some(resident.unwrap_or(0).max(kilobytes));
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
            let (attention, _, _, _) = per_token("model_llama_attend", length);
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
            resident.map_or_else(String::new, |kilobytes| format!(
                "; the resident memory a product added, alone: {}",
                bytes(kilobytes as f64 * 1024.0)
            )),
        );
        print!("{table}");
    }

    // Memory under the scheme, besides the largest product's session.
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
    Ok(())
}
