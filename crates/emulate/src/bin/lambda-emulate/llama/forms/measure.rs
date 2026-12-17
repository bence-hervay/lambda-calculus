//! One product of a matrix and a vector, made again on its own in a
//! chosen form: every row reduced as the form's row on the prepared
//! vector, and a sample of the rescalings after it.

use std::sync::Arc;
use std::time::Instant;

use crate::failure::{Failure, refused};
use lambda_emulate::memory::{Bytes, Resident, reset_peak};
use lambda_library::components::integer::accumulator::ProductForm;
use lambda_library::components::model::llama::Multiplier;
use lambda_library::components::model::llama::components::Rescale;
use lambda_library::evaluation::{
    Application, Component, ComponentIdentity, Evaluator, Held, HeldName, Lifetime, Observer,
    Output, Passed, Preparation, PreparedBy, PreparedValue, Shared, SharedValue, Stage, Staged,
    TermCell,
};
use lambda_library::typed::{List, Signed};
use lambda_library::{Encoding, Integer, LookupRow, StandardLibrary, TernaryRow};
use lambda_reduce::Fuel;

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

/// What a matrix holds that its products read: the rows measured, where
/// they are, and how many the matrix has.
pub struct Matrix {
    /// `layer 3 query`, or `classifier`.
    pub name: String,
    /// The role, or `classifier`.
    pub role: &'static str,
    /// The layer, if not the classifier.
    pub layer: Option<usize>,
    pub rows: Vec<Vec<Integer>>,
    pub multipliers: Vec<Multiplier>,
    /// The rows of the whole matrix.
    pub total_rows: usize,
    pub columns: usize,
    /// How many of `rows` are its first rows, in order; the rest are a
    /// sample of the others.
    pub first: usize,
}

/// One product to measure: a matrix, the vector it had, a form.
pub struct Job {
    pub matrix: Arc<Matrix>,
    pub vector: Arc<Vec<Integer>>,
    pub form: ProductForm,
}

/// The largest a session was, in its own units.
#[derive(Clone, Copy, Default, Debug)]
pub struct Peak {
    pub nodes: usize,
    pub instructions: usize,
    pub heap_objects: usize,
    pub root_entries: usize,
}

impl Peak {
    pub fn absorb(&mut self, other: Self) {
        self.nodes = self.nodes.max(other.nodes);
        self.instructions = self.instructions.max(other.instructions);
        self.heap_objects = self.heap_objects.max(other.heap_objects);
        self.root_entries = self.root_entries.max(other.root_entries);
    }

    /// Its bytes, at the sizes the store and the machine pin: a node is
    /// eight bytes, an instruction twelve, an object on the heap at least
    /// eight. A lower bound: tables and the allocator's slack are left out.
    pub fn bytes(self) -> usize {
        8 * self.nodes + 12 * self.instructions + 8 * self.heap_objects
    }
}

/// What one product cost.
pub struct Measured {
    /// Every row's beta-steps, in the order of the matrix's rows.
    pub rows: Vec<u64>,
    /// The rescalings' beta-steps.
    pub rescales: Vec<u64>,
    pub peak: Peak,
    /// The resident memory the product added, when measured
    /// alone in the process.
    pub resident: Option<Bytes>,
    /// The time the rows took.
    pub seconds: f64,
    /// The nodes of the library's store after the product.
    pub library_nodes: usize,
}

impl Measured {
    /// The beta-steps of the whole product's rows: those measured in
    /// order, and the rest at the mean of the sample.
    pub fn product(&self, matrix: &Matrix) -> f64 {
        let first: u64 = self.rows[..matrix.first].iter().sum();
        let sample = &self.rows[matrix.first..];
        let rest = (matrix.total_rows - matrix.first) as f64;
        if sample.is_empty() {
            return first as f64;
        }
        first as f64 + rest * sample.iter().sum::<u64>() as f64 / sample.len() as f64
    }

    /// The beta-steps of all the product's rescalings.
    pub fn rescales(&self, matrix: &Matrix) -> f64 {
        if self.rescales.is_empty() {
            return 0.0;
        }
        let mean = self.rescales.iter().sum::<u64>() as f64 / self.rescales.len() as f64;
        mean * matrix.total_rows as f64
    }
}

/// Counts the beta-steps of the rows and the rescalings reduced.
pub struct Costs {
    pub row: &'static str,
    pub rows: Vec<u64>,
    pub rescales: Vec<u64>,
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

/// One product of `job`'s matrix and vector in the form whose row is `R`,
/// on rows in the encoding `W`.
pub fn measure<R, P, W>(job: &Job, rescale_sample: usize, alone: bool) -> Result<Measured, Failure>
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
    let before = Resident::read();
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
    let resident = match (tracked, before, Resident::read()) {
        (true, Some(before), Some(after)) => Some(after.peak.saturating_sub(before.now)),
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
        return Err(refused!(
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
pub fn run_job(job: &Job, rescale_sample: usize, alone: bool) -> Result<Measured, Failure> {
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
        ProductForm::Plain => Err(Failure::from("the plain form prepares no vector")),
    }
}

/// Whether the form of `job` holds every weight of its matrix.
pub fn holds(job: &Job) -> Result<(), Failure> {
    let maximum = job.form.maximum_weight().unwrap_or_default();
    let widest = job.matrix.rows.iter().flatten().map(Integer::magnitude).max();
    match widest {
        Some(widest) if widest > maximum => Err(refused!(
            "a weight of {widest}, wider than the {maximum} the {} form holds",
            job.form
        )),
        _ => Ok(()),
    }
}
