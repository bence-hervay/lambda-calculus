//! The runner: one normalizer, a policy for every kind of step, and the
//! report of what ran.

use std::time::Instant;

use lambda_library::{Encoding, Function, ReferenceOverflow, Specified, Typed};
use lambda_reduce::{Fuel, MachineOptions, Normalizer, Outcome, ReadBackLimit};
use lambda_term::TermStore;

use super::error::{StagedError, StepDisagreement};
use super::policy::{Policies, Policy};
use super::report::{ProductShape, Report};
use super::step::Step;
use super::value::Staged;
use crate::sampling::SplitMix64;

/// What a staged run is set up with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RunOptions {
    /// What to do with the steps of each kind.
    pub policies: Policies,
    /// The most beta-steps one step may take.
    pub fuel: Fuel,
    /// The machine every reduced step runs on.
    pub machine: MachineOptions,
    /// The seed of the draws that pick the steps a [`Policy::Sample`]
    /// reduces.
    pub seed: u64,
}

impl RunOptions {
    /// Every step reduced and compared, unlimited fuel, the default
    /// machine.
    pub const DEFAULT: Self = Self {
        policies: Policies::uniform(Policy::Compare),
        fuel: Fuel::UNLIMITED,
        machine: MachineOptions::DEFAULT,
        seed: 1,
    };
}

impl Default for RunOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Runs the steps of forward passes, each as its policy says, in one
/// normalizer that keeps its memory between steps, and reports what every
/// kind of step cost.
///
/// A step that is reduced is its component's term applied to the canonical
/// terms of its inputs, reduced to normal form and decoded; the next step
/// is applied to that normal form. A step that is not reduced hands on its
/// native result, whose canonical term the next reduced step encodes. As
/// canonical terms are normal forms, a run whose every step is reduced
/// reduces the whole pass by a strategy of its own: one component
/// application at a time.
pub struct Runner {
    normalizer: Normalizer,
    policies: Policies,
    fuel: Fuel,
    draws: SplitMix64,
    report: Report,
}

impl Runner {
    /// A runner set up by `options`, with nothing run yet.
    #[must_use]
    pub fn new(options: RunOptions) -> Self {
        Self {
            normalizer: Normalizer::new(options.machine),
            policies: options.policies,
            fuel: options.fuel,
            draws: SplitMix64::new(options.seed),
            report: Report::default(),
        }
    }

    /// What has run so far.
    #[must_use]
    pub const fn report(&self) -> &Report {
        &self.report
    }

    /// What has run so far, leaving an empty report.
    pub fn take_report(&mut self) -> Report {
        std::mem::take(&mut self.report)
    }

    /// The policy that holds for a step of kind `step`: its own, if it has
    /// a term, and [`Policy::Native`] if it has none.
    #[must_use]
    pub const fn policy(&self, step: Step) -> Policy {
        if step.has_term() { self.policies.get(step) } else { Policy::Native }
    }

    /// A step that has no term: `compute`, natively, timed and counted.
    pub fn native<R>(&mut self, step: Step, compute: impl FnOnce() -> R) -> R {
        let started = Instant::now();
        let result = compute();
        let report = self.report.get_mut(step);
        report.steps += 1;
        report.native_time += started.elapsed();
        result
    }

    /// One step of kind `step`: `application` builds its term, the
    /// component applied to the canonical terms of its inputs, and
    /// `native` computes its result natively. Which of them run, the
    /// policy says. `shape` is the shape of the step if it is a product of
    /// a matrix and a vector, for the report to count its products and
    /// its cost by shape.
    ///
    /// # Errors
    ///
    /// Fails if the native result cannot be held, if the machine fails or
    /// runs out of fuel, if the normal form is no value of `B`, or if the
    /// reduced and the native result differ.
    pub fn run<B: Encoding>(
        &mut self,
        store: &mut TermStore,
        step: Step,
        shape: Option<ProductShape>,
        application: impl FnOnce(&mut TermStore) -> Typed<B>,
        native: impl FnOnce() -> Result<B::Value, ReferenceOverflow>,
    ) -> Result<Staged<B>, StagedError> {
        let policy = self.policy(step);
        let index = self.report.get(step).steps;
        self.report.get_mut(step).steps += 1;
        let reduce = match policy {
            Policy::Native => false,
            Policy::Sample { one_in } => self.draws.next_u64() % u64::from(one_in.max(1)) == 0,
            Policy::Compare | Policy::Lambda => true,
        };
        let native = if policy == Policy::Lambda {
            None
        } else {
            let started = Instant::now();
            let value = native().map_err(|overflow| StagedError::Reference { step, overflow })?;
            self.report.get_mut(step).native_time += started.elapsed();
            Some(value)
        };
        let native = match (reduce, native) {
            (false, Some(value)) => return Ok(Staged::native(value)),
            (_, native) => native,
        };
        let started = Instant::now();
        let application = application(store);
        let reduction = self
            .normalizer
            .normalize(store, application.term(), self.fuel, ReadBackLimit::UNLIMITED)
            .map_err(|error| StagedError::Machine { step, error })?;
        let Outcome::Finished(normal_form) = reduction.outcome else {
            return Err(StagedError::OutOfFuel { step, fuel: self.fuel });
        };
        let value = B::decode(store, normal_form).map_err(|error| StagedError::NotCanonical {
            step,
            normal_form,
            error,
        })?;
        if let Some(shape) = shape {
            let cost = self.report.shape_mut(step, shape);
            cost.reduced += 1;
            cost.beta_steps += reduction.metrics.beta_steps;
        }
        let report = self.report.get_mut(step);
        report.reduced += 1;
        report.products += shape.map_or(0, ProductShape::products);
        report.beta_steps += reduction.metrics.beta_steps;
        report.instructions += reduction.metrics.instructions;
        report.reduction_time += started.elapsed();
        if let Some(native) = native {
            report.compared += 1;
            if native != value {
                report.disagreements += 1;
                return Err(StagedError::Disagreement(Box::new(StepDisagreement {
                    step,
                    index,
                    application: application.term(),
                    reduced: format!("{value:?}"),
                    native: format!("{native:?}"),
                })));
            }
        }
        Ok(Staged::reduced(value, Typed::assume(normal_form)))
    }

    /// One step of kind `step` that is `function` applied to `input`: the
    /// function's term applied to the input's, and its reference to the
    /// input's value.
    ///
    /// # Errors
    ///
    /// Fails as [`run`](Self::run) does.
    pub fn apply<A: Encoding, B: Encoding>(
        &mut self,
        store: &mut TermStore,
        step: Step,
        function: &Specified<Function<A, B>>,
        input: &mut Staged<A>,
    ) -> Result<Staged<B>, StagedError> {
        let value = input.value().clone();
        self.run(
            store,
            step,
            None,
            |store| {
                let argument = input.term(store);
                function.term().apply(argument, store)
            },
            || function.reference().and_then(|reference| reference(value)),
        )
    }
}
