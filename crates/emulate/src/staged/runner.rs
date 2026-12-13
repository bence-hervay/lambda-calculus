//! The runner: one normalizer, a policy for every kind of step, a store
//! for every step, and the report of what ran.

use std::time::Instant;

use lambda_library::{Encoding, Function, Library, ReferenceOverflow, Specified, Typed};
use lambda_reduce::{Fuel, MachineOptions, Normalizer, Outcome, ReadBackLimit};
use lambda_syntax::blc::BitLimit;
use lambda_term::{Digester, Importer, TermStore};

use super::error::{SavedApplication, StagedError, StepDisagreement};
use super::policy::{Policies, Policy};
use super::recipe::{Part, Recipe};
use super::report::{ProductShape, Report, Work};
use super::step::Step;
use crate::journal::{Application, Computed, Cost, Entry, Journal};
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

/// The store a step is built and reduced in, and the store its components
/// come from.
pub struct StepStore<'a> {
    pub(super) library: &'a TermStore,
    pub(super) store: &'a mut TermStore,
    pub(super) importer: &'a mut Importer,
}

impl StepStore<'_> {
    /// A component's term, copied from the library's store into the
    /// step's.
    pub fn import<T>(&mut self, term: Typed<T>) -> Typed<T> {
        Typed::assume(self.importer.import(self.library, term.term(), self.store))
    }

    /// The canonical term of `value`, in the step's store.
    pub fn encode<T: Encoding>(&mut self, value: &T::Value) -> Typed<T> {
        T::encode(value, self.store)
    }

    /// The step's store, to apply terms in.
    pub const fn store(&mut self) -> &mut TermStore {
        self.store
    }
}

/// Runs the steps of forward passes, each as its policy says, and reports
/// what every kind of step cost.
///
/// A step that is reduced has a store of its own: its component's term is
/// copied in from the library's store, applied to the canonical terms of
/// its inputs, reduced to normal form, and read back to a plain value;
/// then the store is dropped, and the next step is built from that value.
/// As a canonical term is a normal form that reads back to its value, the
/// next step's input is the normal form the step before left, and a run
/// whose every step is reduced reduces the whole pass by a strategy of its
/// own, one component application at a time, in memory bounded by the
/// largest step. The one normalizer keeps its memory from step to step.
pub struct Runner {
    normalizer: Normalizer,
    importer: Importer,
    library_digests: Digester,
    value_digests: Digester,
    policies: Policies,
    fuel: Fuel,
    draws: SplitMix64,
    report: Report,
    journal: Journal,
}

impl Runner {
    /// A runner set up by `options`, with nothing run yet.
    #[must_use]
    pub fn new(options: RunOptions) -> Self {
        Self {
            normalizer: Normalizer::new(options.machine),
            importer: Importer::new(),
            library_digests: Digester::new(),
            value_digests: Digester::new(),
            policies: options.policies,
            fuel: options.fuel,
            draws: SplitMix64::new(options.seed),
            report: Report::default(),
            journal: Journal::new(options.machine),
        }
    }

    /// The journal of every step so far.
    #[must_use]
    pub const fn journal(&self) -> &Journal {
        &self.journal
    }

    /// The journal of every step so far, leaving an empty one.
    pub fn take_journal(&mut self) -> Journal {
        let machine = self.journal.machine();
        std::mem::replace(&mut self.journal, Journal::new(machine))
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

    /// A step that has no term: `compute`, natively, timed and counted as
    /// `operations` scalar operations.
    pub fn native<R>(&mut self, step: Step, operations: u64, compute: impl FnOnce() -> R) -> R {
        let started = Instant::now();
        let result = compute();
        let elapsed = started.elapsed();
        let report = self.report.get_mut(step);
        report.steps += 1;
        report.operations += operations;
        report.unreduced_operations += operations;
        report.native_time += elapsed;
        report.unreduced_time += elapsed;
        self.journal.push_entry(Entry {
            step,
            policy: Policy::Native,
            computed: Computed::Native,
            operations,
            application: None,
            cost: None,
        });
        result
    }

    /// One step of kind `step`: `recipe` writes its application, the
    /// library's components applied to the model's weights and to the
    /// values of its inputs, into the journal, and builds its term in the
    /// step's store if it is to be reduced; `native` computes its result
    /// natively. Which of them run, the policy says; the journal has an
    /// entry for the step either way, with its result. `work` is how much
    /// work the step is, for the report: its shape if it is a product of
    /// a matrix and a vector.
    ///
    /// # Errors
    ///
    /// Fails if the recipe cannot be written, if the native result cannot
    /// be held, if the machine fails or runs out of fuel, if the normal
    /// form is no value of `B`, or if the reduced and the native result
    /// differ.
    pub fn run<B: Encoding>(
        &mut self,
        library: &Library,
        step: Step,
        work: Work,
        recipe: impl FnOnce(&mut Recipe<'_>) -> Result<Part<B>, StagedError>,
        native: impl FnOnce() -> Result<B::Value, ReferenceOverflow>,
    ) -> Result<B::Value, StagedError> {
        let policy = self.policy(step);
        let (operations, shape) = (work.operations(), work.shape());
        let report = self.report.get_mut(step);
        let index = report.steps;
        report.steps += 1;
        report.operations += operations;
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
            let elapsed = started.elapsed();
            let report = self.report.get_mut(step);
            report.native_time += elapsed;
            if !reduce {
                report.unreduced_operations += operations;
                report.unreduced_time += elapsed;
            }
            Some(value)
        };
        let started = Instant::now();
        let mut store = TermStore::new();
        let first = self.journal.next_node();
        let mut writing = Recipe {
            library,
            journal: &mut self.journal,
            store: &mut store,
            importer: &mut self.importer,
            library_digests: &mut self.library_digests,
            value_digests: &mut self.value_digests,
            build: reduce,
            limit: BitLimit::DEFAULT,
            step,
        };
        let part = match recipe(&mut writing) {
            Ok(part) => part,
            Err(error) => {
                self.journal.truncate_nodes(first);
                return Err(error);
            }
        };
        let root = part.node();
        let Some(application) = part.term() else {
            let value = native.expect("a native result for a step that is not reduced");
            let term = B::encode(&value, &mut store).term();
            let result = self.intern(step, &store, term, first)?;
            let application = Some(Application { first, root, result });
            let computed = Computed::Native;
            self.journal.push_entry(Entry {
                step,
                policy,
                computed,
                operations,
                application,
                cost: None,
            });
            return Ok(value);
        };
        let reduction = self
            .normalizer
            .normalize(&mut store, application, self.fuel, ReadBackLimit::UNLIMITED)
            .map_err(|error| StagedError::Machine { step, error });
        let reduction = match reduction {
            Ok(reduction) => reduction,
            Err(error) => {
                self.journal.truncate_nodes(first);
                return Err(error);
            }
        };
        let Outcome::Finished(normal_form) = reduction.outcome else {
            self.journal.truncate_nodes(first);
            return Err(StagedError::OutOfFuel { step, fuel: self.fuel });
        };
        let value = match B::decode(&store, normal_form) {
            Ok(value) => value,
            Err(error) => {
                self.journal.truncate_nodes(first);
                return Err(StagedError::NotCanonical { step, normal_form, error });
            }
        };
        let beta_steps = reduction.metrics.beta_steps;
        if let Some(shape) = shape {
            let cost = self.report.shape_mut(step, shape);
            cost.reduced += 1;
            cost.beta_steps += beta_steps;
        }
        let report = self.report.get_mut(step);
        report.reduced += 1;
        report.products += shape.map_or(0, ProductShape::products);
        report.beta_steps += beta_steps;
        report.instructions += reduction.metrics.instructions;
        report.peak_nodes = report.peak_nodes.max(store.len());
        report.reduction_time += started.elapsed();
        if let Some(native) = &native {
            report.compared += 1;
            if *native != value {
                report.disagreements += 1;
                self.journal.truncate_nodes(first);
                return Err(StagedError::Disagreement(Box::new(StepDisagreement {
                    step,
                    index,
                    application: SavedApplication::new(store, application),
                    reduced: format!("{value:?}"),
                    native: format!("{native:?}"),
                })));
            }
        }
        let result = self.intern(step, &store, normal_form, first)?;
        let computed = if native.is_some() { Computed::Compared } else { Computed::Reduced };
        self.journal.push_entry(Entry {
            step,
            policy,
            computed,
            operations,
            application: Some(Application { first, root, result }),
            cost: Some(Cost::of(&reduction.metrics)),
        });
        Ok(value)
    }

    /// The place in the journal of the result `term` of a step whose
    /// recipe starts at `first`, which is forgotten if the result cannot
    /// be kept.
    fn intern(
        &mut self,
        step: Step,
        store: &TermStore,
        term: lambda_term::TermId,
        first: crate::journal::NodeIndex,
    ) -> Result<crate::journal::ValueId, StagedError> {
        let interned =
            self.journal.intern_value(store, term, &mut self.value_digests, BitLimit::DEFAULT);
        interned.map_err(|error| {
            self.journal.truncate_nodes(first);
            StagedError::ValueTooLarge { step, error }
        })
    }

    /// One step of kind `step` that applies a function to `input`:
    /// `function` writes the function, a component of the library applied
    /// to what it is fixed with, and `reference` is the same function
    /// natively.
    ///
    /// # Errors
    ///
    /// Fails as [`run`](Self::run) does.
    pub fn apply<A: Encoding, B: Encoding>(
        &mut self,
        library: &Library,
        step: Step,
        function: impl FnOnce(&mut Recipe<'_>) -> Result<Part<Function<A, B>>, StagedError>,
        reference: &Specified<Function<A, B>>,
        input: &A::Value,
    ) -> Result<B::Value, StagedError> {
        self.run(
            library,
            step,
            Work::Operations(0),
            |recipe| {
                let function = function(recipe)?;
                let argument = recipe.value::<A>(input)?;
                Ok(recipe.apply(function, argument))
            },
            || reference.reference().and_then(|reference| reference(input.clone())),
        )
    }
}
