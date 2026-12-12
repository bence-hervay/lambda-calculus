//! What a run did, kind of step by kind of step.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use super::step::Step;

/// What the steps of one kind cost and how they were checked.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StepReport {
    /// Steps run.
    pub steps: u64,
    /// Steps reduced as terms.
    pub reduced: u64,
    /// Reduced steps whose normal form was compared with the native
    /// result.
    pub compared: u64,
    /// Compared steps that disagreed. A disagreement stops the run, so
    /// this is one at most.
    pub disagreements: u64,
    /// Scalar operations of every step, as the definition writes them:
    /// every multiplication, addition, subtraction, division, shift,
    /// comparison, square root, reciprocal, elementary function and table
    /// lookup, and every entry read from a table. A product of a matrix
    /// and a vector is a multiplication and an addition a product of two
    /// numbers. Steps whose operations are not counted add none.
    pub operations: u64,
    /// The operations of the steps that were not reduced.
    pub unreduced_operations: u64,
    /// Products of two numbers in the reduced steps, where a step is a
    /// product of a matrix and a vector: its rows times its columns.
    pub products: u64,
    /// Beta-steps of the reduced steps.
    pub beta_steps: u64,
    /// Machine instructions of the reduced steps.
    pub instructions: u64,
    /// The most nodes the store of a reduced step held: its application
    /// and its normal form.
    pub peak_nodes: usize,
    /// Time spent building, reducing and decoding the terms.
    pub reduction_time: Duration,
    /// Time spent computing natively.
    pub native_time: Duration,
    /// The native time of the steps that were not reduced.
    pub unreduced_time: Duration,
}

impl StepReport {
    /// Beta-steps a product of two numbers, where products were counted.
    #[must_use]
    pub fn beta_steps_a_product(&self) -> Option<f64> {
        (self.products > 0).then(|| self.beta_steps as f64 / self.products as f64)
    }
}

/// The shape of a product of a matrix and a vector.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ProductShape {
    /// The rows of the matrix: the length of the result.
    pub rows: usize,
    /// The columns of the matrix: the length of the vector.
    pub columns: usize,
}

impl ProductShape {
    /// The products of two numbers it takes: rows times columns.
    #[must_use]
    pub const fn products(self) -> u64 {
        (self.rows as u64).saturating_mul(self.columns as u64)
    }
}

/// How much work a step is: a product of a matrix and a vector of a shape,
/// or a number of scalar operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Work {
    /// A product of a matrix and a vector: a multiplication and an addition
    /// a product of two numbers.
    Product(ProductShape),
    /// So many scalar operations; none where they are not counted.
    Operations(u64),
}

impl Work {
    /// The scalar operations.
    #[must_use]
    pub const fn operations(self) -> u64 {
        match self {
            Self::Product(shape) => shape.products().saturating_mul(2),
            Self::Operations(operations) => operations,
        }
    }

    /// The shape, for a product.
    #[must_use]
    pub const fn shape(self) -> Option<ProductShape> {
        match self {
            Self::Product(shape) => Some(shape),
            Self::Operations(_) => None,
        }
    }
}

/// What the reduced steps of one kind and one shape cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ShapeCost {
    /// How many were reduced.
    pub reduced: u64,
    /// Their beta-steps.
    pub beta_steps: u64,
}

/// A [`StepReport`] for every kind of step, and the cost of the reduced
/// products by kind and shape.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Report {
    by_step: [StepReport; Step::ALL.len()],
    by_shape: BTreeMap<(Step, ProductShape), ShapeCost>,
}

impl Report {
    /// The report of the steps of kind `step`.
    #[must_use]
    pub const fn get(&self, step: Step) -> &StepReport {
        &self.by_step[step.index()]
    }

    /// The report of the steps of kind `step`, to add to.
    pub const fn get_mut(&mut self, step: Step) -> &mut StepReport {
        &mut self.by_step[step.index()]
    }

    /// The cost of the reduced products of every kind and shape.
    #[must_use]
    pub const fn shapes(&self) -> &BTreeMap<(Step, ProductShape), ShapeCost> {
        &self.by_shape
    }

    /// The cost of the reduced products of kind `step` and shape `shape`,
    /// to add to.
    pub fn shape_mut(&mut self, step: Step, shape: ProductShape) -> &mut ShapeCost {
        self.by_shape.entry((step, shape)).or_default()
    }

    /// Every kind with at least one step, and its report.
    pub fn kinds(&self) -> impl Iterator<Item = (Step, &StepReport)> {
        Step::ALL
            .into_iter()
            .map(|step| (step, self.get(step)))
            .filter(|(_, report)| report.steps > 0)
    }

    /// The most nodes the store of any reduced step held: the memory of
    /// the run's terms, which one step bounds.
    #[must_use]
    pub fn peak_nodes(&self) -> usize {
        self.by_step.iter().map(|report| report.peak_nodes).max().unwrap_or(0)
    }

    /// The scalar operations of every step that counts them.
    #[must_use]
    pub fn operations(&self) -> u64 {
        self.by_step.iter().map(|report| report.operations).sum()
    }

    /// The scalar operations of the steps that were not reduced.
    #[must_use]
    pub fn unreduced_operations(&self) -> u64 {
        self.by_step.iter().map(|report| report.unreduced_operations).sum()
    }

    /// The kinds with work that was not reduced, the most operations
    /// first, then the most native time.
    #[must_use]
    pub fn unreduced(&self) -> Vec<(Step, &StepReport)> {
        let mut kinds: Vec<_> = self
            .kinds()
            .filter(|(_, report)| report.unreduced_operations > 0 || report.reduced < report.steps)
            .collect();
        kinds.sort_by(|(_, left), (_, right)| {
            (right.unreduced_operations, right.unreduced_time)
                .cmp(&(left.unreduced_operations, left.unreduced_time))
        });
        kinds
    }
}

/// A time in seconds, or in milliseconds below a second.
fn time(duration: Duration) -> String {
    let seconds = duration.as_secs_f64();
    if seconds >= 1.0 { format!("{seconds:.3} s") } else { format!("{:.3} ms", seconds * 1e3) }
}

/// `part` of `whole` in per cent, or nothing of nothing.
fn share(part: f64, whole: f64) -> String {
    if whole > 0.0 { format!("{:.1}%", 100.0 * part / whole) } else { String::new() }
}

/// Three tables: every kind that ran; what was not reduced, ranked by its
/// operations, with a line on how much was; and the shapes of the reduced
/// products, if there were any.
impl fmt::Display for Report {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "| step | run | reduced | compared | disagreements | operations | beta-steps | \
             a product | peak nodes | reduction | native |"
        )?;
        writeln!(formatter, "|---|---|---|---|---|---|---|---|---|---|---|")?;
        for (step, report) in self.kinds() {
            let native = time(report.native_time);
            if !step.has_term() {
                writeln!(
                    formatter,
                    "| {step} | {} | native only: no term yet | | | {} | | | | | {native} |",
                    report.steps, report.operations
                )?;
                continue;
            }
            let a_product = report
                .beta_steps_a_product()
                .map_or_else(String::new, |value| format!("{value:.1}"));
            writeln!(
                formatter,
                "| {step} | {} | {} | {} | {} | {} | {} | {a_product} | {} | {} | {native} |",
                report.steps,
                report.reduced,
                report.compared,
                report.disagreements,
                report.operations,
                report.beta_steps,
                report.peak_nodes,
                time(report.reduction_time),
            )?;
        }
        let unreduced = self.unreduced();
        let operations = self.operations() as f64;
        let native_seconds: f64 =
            unreduced.iter().map(|(_, report)| report.unreduced_time.as_secs_f64()).sum();
        if !unreduced.is_empty() {
            writeln!(
                formatter,
                "\n| not reduced | operations | share of all operations | native time | \
                 share of native time | why |"
            )?;
            writeln!(formatter, "|---|---|---|---|---|---|")?;
            for (step, report) in unreduced {
                let seconds = report.unreduced_time.as_secs_f64();
                let why = if step.has_term() { "its policy" } else { "no term yet" };
                writeln!(
                    formatter,
                    "| {step} | {} | {} | {} | {} | {why} |",
                    report.unreduced_operations,
                    share(report.unreduced_operations as f64, operations),
                    time(report.unreduced_time),
                    share(seconds, native_seconds)
                )?;
            }
        }
        let reduced = self.operations() - self.unreduced_operations();
        writeln!(
            formatter,
            "\nReduced as terms: {reduced} of {} counted operations ({}); the largest store \
             of a step held {} nodes.",
            self.operations(),
            share(reduced as f64, operations),
            self.peak_nodes()
        )?;
        if self.by_shape.is_empty() {
            return Ok(());
        }
        writeln!(
            formatter,
            "\n| step | rows | columns | reduced | beta-steps a step | beta-steps a product |"
        )?;
        writeln!(formatter, "|---|---|---|---|---|---|")?;
        for (&(step, shape), cost) in &self.by_shape {
            let a_step = cost.beta_steps as f64 / cost.reduced.max(1) as f64;
            let a_product = a_step / shape.products().max(1) as f64;
            writeln!(
                formatter,
                "| {step} | {} | {} | {} | {a_step:.0} | {a_product:.1} |",
                shape.rows, shape.columns, cost.reduced
            )?;
        }
        Ok(())
    }
}
