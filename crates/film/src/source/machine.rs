//! A reduction run by the machine, shown as its shared forms.

use lambda_reduce::{
    CopiedValues, Fuel, Machine, MachineOptions, Outcome, ReadBackLimit, SharedFormOptions,
};
use lambda_syntax::named::Definitions;
use lambda_term::{NodeLimit, TermId, TermStore};

use super::SourceError;
use super::stepped::read_term;

/// The most beta-steps a machine source takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MachineStepLimit(u64);

impl MachineStepLimit {
    /// A hundred million beta-steps.
    pub const DEFAULT: Self = Self(100_000_000);

    /// A limit of `steps` beta-steps.
    #[must_use]
    pub const fn steps(steps: u64) -> Self {
        Self(steps)
    }

    /// The beta-steps it allows.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// How a machine source writes the terms it shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MachineSourceOptions {
    /// The most beta-steps it takes.
    pub limit: MachineStepLimit,
    /// The most nodes a shared form it shows may have.
    pub nodes: NodeLimit,
    /// The closed values written out in every place they are used rather
    /// than bound once.
    pub copied_values: CopiedValues,
}

impl MachineSourceOptions {
    /// The default limits, and closed values up to the machine's default
    /// size written in place.
    pub const DEFAULT: Self = Self {
        limit: MachineStepLimit::DEFAULT,
        nodes: NodeLimit::nodes(50_000_000),
        copied_values: CopiedValues::DEFAULT,
    };
}

/// A term reduced by the machine as far as a frame asks, never back.
///
/// The state after `k` beta-steps is the machine's shared form there: a
/// lambda term that reduces to the term the machine stands for by
/// contracting its bindings, with the machine's sharing kept, so that it is
/// drawn at the size of what the machine holds and not of the tree it
/// stands for. The normal form is the term itself.
pub struct MachineTerm {
    store: TermStore,
    machine: Machine,
    options: MachineSourceOptions,
    /// The beta-steps taken.
    reached: u64,
    /// The shared form there.
    form: TermId,
    /// All the beta-steps, once known.
    total: Option<u64>,
    /// Whether this machine has reached the normal form.
    finished: bool,
    start: TermId,
}

impl std::fmt::Debug for MachineTerm {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MachineTerm")
            .field("reached", &self.reached)
            .field("total", &self.total)
            .finish_non_exhaustive()
    }
}

fn machine_error(error: impl std::fmt::Display) -> SourceError {
    SourceError::Step(error.to_string())
}

impl MachineTerm {
    /// The reduction of `term`, in `store`, by the machine.
    ///
    /// # Errors
    ///
    /// Fails if the machine cannot take the term, or its first shared form
    /// is larger than the options allow.
    pub fn new(
        mut store: TermStore,
        term: TermId,
        options: MachineSourceOptions,
    ) -> Result<Self, SourceError> {
        let mut machine =
            Machine::new(&store, term, MachineOptions::DEFAULT).map_err(machine_error)?;
        let shared = SharedFormOptions { copied_values: options.copied_values };
        let form =
            machine.shared_form_with(&mut store, options.nodes, shared).map_err(machine_error)?;
        Ok(Self {
            store,
            machine,
            options,
            reached: 0,
            form: form.term(),
            total: None,
            finished: false,
            start: term,
        })
    }

    /// The store its terms are in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// Takes the reduction to `state` beta-steps, or to its normal form if
    /// that comes sooner. A state before the last reached is not gone back
    /// to: the last stays.
    ///
    /// # Errors
    ///
    /// Fails if that is past the limit on beta-steps, or the machine fails.
    pub fn reach(&mut self, state: u64) -> Result<(), SourceError> {
        if state <= self.reached || self.finished {
            return Ok(());
        }
        let limit = self.options.limit;
        if state > limit.get() {
            return Err(SourceError::TooManyBetaSteps { limit });
        }
        let fuel = Fuel::steps(state - self.reached);
        let outcome = self
            .machine
            .run(&mut self.store, fuel, ReadBackLimit::UNLIMITED)
            .map_err(machine_error)?;
        self.reached = self.machine.metrics().beta_steps;
        match outcome {
            Outcome::Finished(normal) => {
                self.form = normal;
                self.total = Some(self.reached);
                self.finished = true;
            }
            Outcome::OutOfFuel(()) | Outcome::OutOfReadBack(()) => {
                let shared = SharedFormOptions { copied_values: self.options.copied_values };
                let form = self
                    .machine
                    .shared_form_with(&mut self.store, self.options.nodes, shared)
                    .map_err(machine_error)?;
                self.form = form.term();
            }
        }
        Ok(())
    }

    /// The number of beta-steps to the normal form, found by a machine of
    /// its own, which leaves this one where it is.
    ///
    /// # Errors
    ///
    /// Fails if that is past the limit on beta-steps, or the machine fails.
    pub fn total(&mut self) -> Result<u64, SourceError> {
        if let Some(total) = self.total {
            return Ok(total);
        }
        let limit = self.options.limit;
        let mut machine = Machine::new(&self.store, self.start, MachineOptions::DEFAULT)
            .map_err(machine_error)?;
        let outcome = machine
            .run(&mut self.store, Fuel::steps(limit.get()), ReadBackLimit::UNLIMITED)
            .map_err(machine_error)?;
        match outcome {
            Outcome::Finished(_) => {
                let total = machine.metrics().beta_steps;
                self.total = Some(total);
                Ok(total)
            }
            Outcome::OutOfFuel(()) | Outcome::OutOfReadBack(()) => {
                Err(SourceError::TooManyBetaSteps { limit })
            }
        }
    }

    /// Reads `text` into its store, the names of `definitions` standing
    /// for their terms.
    ///
    /// # Errors
    ///
    /// Fails if the text is no term.
    pub fn read(
        &mut self,
        text: &str,
        definitions: &dyn Definitions,
    ) -> Result<TermId, SourceError> {
        read_term(text, &mut self.store, definitions)
    }

    /// The beta-steps reached.
    #[must_use]
    pub const fn reached(&self) -> u64 {
        self.reached
    }

    /// The term of the state reached last.
    #[must_use]
    pub const fn current(&self) -> TermId {
        self.form
    }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::named::parse;

    use super::*;

    #[test]
    fn a_machine_source_goes_forward_and_finishes_at_the_normal_form() {
        let mut store = TermStore::new();
        let term = parse("(λf x. f (f (f x))) (λf x. f (f x))", &mut store).unwrap();
        let normal =
            lambda_reduce::normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
                .unwrap();
        let mut source = MachineTerm::new(store, term, MachineSourceOptions::DEFAULT).unwrap();
        let total = source.total().unwrap();
        assert!(total > 2);
        assert_eq!(source.reached(), 0);
        source.reach(2).unwrap();
        assert_eq!(source.reached(), 2);
        // Back is not gone to.
        source.reach(1).unwrap();
        assert_eq!(source.reached(), 2);
        source.reach(u64::from(u32::MAX)).unwrap_err();
        source.reach(total + 5).unwrap();
        assert_eq!(source.reached(), total);
        let normal = match normal {
            lambda_reduce::Reduction { outcome: Outcome::Finished(normal), .. } => normal,
            other => panic!("{other:?}"),
        };
        assert_eq!(source.current(), normal);
    }

    #[test]
    fn a_machine_source_past_its_limit_is_an_error() {
        let mut store = TermStore::new();
        let term = parse("(λx. x x) (λx. x x)", &mut store).unwrap();
        let options = MachineSourceOptions {
            limit: MachineStepLimit::steps(50),
            ..MachineSourceOptions::DEFAULT
        };
        let mut source = MachineTerm::new(store, term, options).unwrap();
        let limit = MachineStepLimit::steps(50);
        assert_eq!(source.total(), Err(SourceError::TooManyBetaSteps { limit }));
        source.reach(40).unwrap();
        assert_eq!(source.reach(51), Err(SourceError::TooManyBetaSteps { limit }));
    }
}
