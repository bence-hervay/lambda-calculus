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
    /// Products of two numbers in the reduced steps, where a step is a
    /// product of a matrix and a vector: its rows times its columns.
    pub products: u64,
    /// Beta-steps of the reduced steps.
    pub beta_steps: u64,
    /// Machine instructions of the reduced steps.
    pub instructions: u64,
    /// Time spent building, reducing and decoding the terms.
    pub reduction_time: Duration,
    /// Time spent computing natively.
    pub native_time: Duration,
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
}

/// A table of the kinds that ran, and one of the shapes of the reduced
/// products if there were any.
impl fmt::Display for Report {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "| step | run | reduced | compared | disagreements | beta-steps | a product | \
             reduction | native |"
        )?;
        writeln!(formatter, "|---|---|---|---|---|---|---|---|---|")?;
        for (step, report) in self.kinds() {
            if !step.has_term() {
                writeln!(
                    formatter,
                    "| {step} | {} | native only: no term yet | | | | | | {:.3} s |",
                    report.steps,
                    report.native_time.as_secs_f64()
                )?;
                continue;
            }
            let a_product = report
                .beta_steps_a_product()
                .map_or_else(String::new, |value| format!("{value:.1}"));
            writeln!(
                formatter,
                "| {step} | {} | {} | {} | {} | {} | {a_product} | {:.3} s | {:.3} s |",
                report.steps,
                report.reduced,
                report.compared,
                report.disagreements,
                report.beta_steps,
                report.reduction_time.as_secs_f64(),
                report.native_time.as_secs_f64()
            )?;
        }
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
