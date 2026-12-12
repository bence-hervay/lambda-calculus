//! What a run did, kind of step by kind of step.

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

/// A [`StepReport`] for every kind of step.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Report {
    by_step: [StepReport; Step::ALL.len()],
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

    /// Every kind with at least one step, and its report.
    pub fn kinds(&self) -> impl Iterator<Item = (Step, &StepReport)> {
        Step::ALL
            .into_iter()
            .map(|step| (step, self.get(step)))
            .filter(|(_, report)| report.steps > 0)
    }
}

/// A table of the kinds that ran.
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
        Ok(())
    }
}
