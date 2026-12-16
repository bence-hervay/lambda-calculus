//! An evaluator that decides, component by component, how an application
//! is computed.

use std::collections::HashMap;
use std::fmt;

use lambda_reduce::{
    CompactionPolicy, Fuel, MachineError, MachineMetrics, MachineOptions, Outcome, ReadBackLimit,
    RootId, Session, SessionError, SessionOptions, SessionSize,
};
use lambda_term::option::named_option;
use lambda_term::{TermId, TermStore, term_digest};

use super::argument::Arguments;
use super::carried::Carrying;
use super::component::{Component, ComponentIdentity, Output, Passed};
use super::entering::{Entering, Passing, Passings};
use super::evaluator::{Evaluator, native};
use super::letters::Letters;
use super::shared::TermCell;
use super::stepped::Stepped;
use crate::encoding::{DecodeError, Encoding};
use crate::library::{Library, NormalizeError, OutOfFuel};

/// How a staged evaluator computes one application of a component.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Stage {
    /// By its native definition, every child natively too.
    Native,
    /// By reducing its term applied to the arguments' terms.
    Reduce,
    /// Both, the reduced result kept and the two compared.
    Compare,
    /// By its native definition, every child staged by its own policy.
    Descend,
}

named_option! {
    Stage: "stage" {
        Native => "native",
        Reduce => "reduce",
        Compare => "compare",
        Descend => "descend",
    }
}

/// Chooses the stage of every application from the component's identity,
/// and how a result carried from it is passed on.
pub trait Policy {
    /// The stage of the next application of `component`.
    fn stage(&mut self, component: &ComponentIdentity) -> Stage;

    /// How the result of the next application of `component`, if it is
    /// reduced and given a cell to carry its result in
    /// ([`apply_carried`](Evaluator::apply_carried)), is passed to the
    /// application it is carried to: as the root of its reduction, held in
    /// the cell, or entered again. By default as the component was measured
    /// to be cheaper (`measured`, its [`CARRYING`](Component::CARRYING)).
    fn carrying(&mut self, component: &ComponentIdentity, measured: Carrying) -> Carrying {
        let _ = component;
        measured
    }
}

impl<F: FnMut(&ComponentIdentity) -> Stage> Policy for F {
    fn stage(&mut self, component: &ComponentIdentity) -> Stage {
        self(component)
    }
}

/// How many descents enclose an application: none for one the caller
/// asked for, one for a child applied by the native definition of a
/// component descended into, and so on.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Descents(u32);

impl Descents {
    /// No descent: an application the caller asked for.
    pub const NONE: Self = Self(0);

    /// `count` descents: the place of an application that was recorded,
    /// read back, as from a journal kept on disk.
    #[must_use]
    pub const fn new(count: u32) -> Self {
        Self(count)
    }

    /// The number of descents.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// One descent further in.
    const fn deeper(self) -> Self {
        Self(self.0 + 1)
    }
}

impl fmt::Display for Descents {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// One application a staged evaluator has finished.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Application {
    /// The component applied.
    pub component: ComponentIdentity,
    /// How it was computed.
    pub stage: Stage,
    /// How many descents enclose it.
    pub descents: Descents,
    /// What reducing it cost, if it was reduced.
    pub reduction: Option<MachineMetrics>,
    /// How each argument reached the reduction, if it was reduced: which
    /// chain of bindings the reduction stands for.
    pub passings: Option<Passings>,
}

/// Is told of every application a staged evaluator makes: a journal.
pub trait Observer {
    /// An application of `C` to `arguments` is about to be computed.
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>);

    /// It is finished, with `output`.
    fn finished<C: Component>(&mut self, application: &Application, output: &Output<C>);
}

/// No journal.
impl Observer for () {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, _: &Application, _: &Output<C>) {}
}

/// Why a staged evaluator could not evaluate an application.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StagedError {
    /// The library has no definition of the component's name.
    Undefined {
        /// The name.
        name: &'static str,
    },
    /// Reducing the application did not finish.
    Reduction {
        /// The component.
        component: ComponentIdentity,
        /// Why.
        error: Box<NormalizeError>,
    },
    /// The normal form was not the canonical term of a result.
    Decode {
        /// The component.
        component: ComponentIdentity,
        /// Why.
        error: Box<DecodeError>,
    },
    /// The reduced and the native results differ.
    Disagreement {
        /// The component.
        component: ComponentIdentity,
        /// The reduced result, shown.
        reduced: String,
        /// The native result, shown.
        native: String,
    },
}

impl fmt::Display for StagedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Undefined { name } => write!(formatter, "the library does not define `{name}`"),
            Self::Reduction { component, error } => {
                write!(formatter, "reducing an application of {component}: {error}")
            }
            Self::Decode { component, error } => {
                write!(formatter, "reading the result of {component}: {error}")
            }
            Self::Disagreement { component, reduced, native } => write!(
                formatter,
                "{component} reduces to {reduced} where its native definition gives {native}"
            ),
        }
    }
}

impl std::error::Error for StagedError {}

/// An evaluator that computes every application as its [`Policy`] says,
/// tells an [`Observer`] of each, and reduces with a fixed limit of fuel
/// for each reduction. It keeps the term and the identity of every
/// component it has met.
///
/// It reduces in one [`Session`] of the machine, which stands for the
/// chain of bindings of everything it has entered and applied: every
/// reduction is the root of a component's term applied to the roots of its
/// arguments. A component's term, a constant held by name, a row of one
/// and an entry of a kept list are entered once and held for the
/// session's life, with what their runs forced: a matrix is compiled once,
/// and a definition applied to a constant is prepared once however many
/// applications follow. A value passed to many applications is entered
/// once and held to the end of the step; a value an application returned
/// and a native definition carries to the next
/// ([`apply_carried`](Evaluator::apply_carried)) is passed as the root of
/// that application, held until the cell it was given is dropped, if the
/// component's results are [carried as roots](Policy::carrying); any other
/// value is entered for its application alone, and let go with it.
/// Every application records, in [`Application::passings`], which
/// argument was entered and which was a root held from before.
///
/// The session holds what its live roots reach: the constants, their rows
/// and the entries of kept lists, the components' terms and what their
/// runs forced, and what the step holds until it is finished. What only
/// released roots held is reclaimed at the next collection, and the store
/// and the program are made again from what is live by a compaction, when
/// a run starts, by [`CompactionPolicy::DEFAULT`] unless
/// [`compacting`](Self::compacting) or [`in_session`](Self::in_session)
/// chose another; so a long run holds a
/// session bounded by what one step reaches. What is entered for one
/// application or one step alone (values, a row of a constant held for
/// each application, a whole such constant) is built in a scratch store,
/// and normal forms are read back into it. The scratch store lasts from
/// one application to the next, so that what rows have in common (the
/// terms of their weights) is built and entered once rather than once a
/// row, and the evaluator replaces it whole once it holds more than some
/// four million nodes; so the library's store, which
/// nothing compacts, grows only with what is held for the session: the
/// constants of [`Lifetime::Session`](super::Lifetime::Session), their
/// rows and the entries of kept lists.
///
/// A run that stops at its fuel or at a limit of the machine is
/// abandoned: the session goes on with every root it holds, and a
/// computation the run left under way, such as a preparation half done,
/// takes up where it stopped when it is forced again.
pub struct Staged<'l, P, O = ()> {
    library: &'l mut Library,
    policy: P,
    observer: O,
    fuel: Fuel,
    session: Session,
    step: u64,
    /// Roots held to the end of the step, or until the cell that holds
    /// one is dropped.
    stepped: Stepped,
    /// What is entered for one application or one step is built in it,
    /// and normal forms are read back into it; it is replaced once it holds
    /// more than `scratch_nodes`.
    scratch: TermStore,
    /// The most nodes the scratch store holds after an application.
    scratch_nodes: usize,
    /// The terms of small values the scratch store holds, forgotten with
    /// it.
    scratch_letters: Letters,
    /// The terms of small values the library's store holds.
    library_letters: Letters,
    components: HashMap<&'static str, Known>,
    /// The root of every definition entered in the session, by name: the
    /// components', and those their arguments apply.
    definitions: HashMap<&'static str, RootId>,
    descents: Descents,
}

/// The most nodes the scratch store holds after an application before the
/// evaluator replaces it with an empty one: what a matrix's rows share is
/// built and entered again once a replacement, and the store costs some
/// twenty bytes a node.
const SCRATCH_NODES: usize = 1 << 22;

/// A component met: its term and its identity.
#[derive(Clone, Copy)]
struct Known {
    term: TermId,
    identity: ComponentIdentity,
}

impl<'l, P: Policy> Staged<'l, P> {
    /// A staged evaluator on `library` with no journal.
    pub fn new(library: &'l mut Library, policy: P, fuel: Fuel) -> Self {
        Self::with_observer(library, policy, (), fuel)
    }
}

impl<'l, P: Policy, O: Observer> Staged<'l, P, O> {
    /// A staged evaluator on `library` that tells `observer` of every
    /// application.
    pub fn with_observer(library: &'l mut Library, policy: P, observer: O, fuel: Fuel) -> Self {
        Self {
            library,
            policy,
            observer,
            fuel,
            session: Session::new(SessionOptions::DEFAULT),
            step: 0,
            stepped: Stepped::default(),
            scratch: TermStore::new(),
            scratch_nodes: SCRATCH_NODES,
            scratch_letters: Letters::default(),
            library_letters: Letters::default(),
            components: HashMap::new(),
            definitions: HashMap::new(),
            descents: Descents::NONE,
        }
    }

    /// The observer.
    pub const fn observer(&self) -> &O {
        &self.observer
    }

    /// The observer, the evaluator done with.
    pub fn into_observer(self) -> O {
        self.observer
    }

    /// The evaluator, reducing in a session that compacts by `compaction`
    /// in place of [`CompactionPolicy::DEFAULT`], on the default machine.
    /// What was entered is entered again as it is needed.
    #[must_use]
    pub fn compacting(self, compaction: CompactionPolicy) -> Self {
        self.in_session(SessionOptions { machine: MachineOptions::DEFAULT, compaction })
    }

    /// The evaluator, reducing in a session of `options`: the machine's
    /// options, its collection among them, and the compaction. What was
    /// entered is entered again as it is needed.
    #[must_use]
    pub fn in_session(mut self, options: SessionOptions) -> Self {
        self.session = Session::new(options);
        self.definitions.clear();
        self.stepped = Stepped::default();
        self
    }

    /// What every reduction in the session has cost.
    pub fn session_metrics(&self) -> &MachineMetrics {
        self.session.metrics()
    }

    /// How much the session holds now.
    pub fn session_size(&self) -> SessionSize {
        self.session.size()
    }

    /// How many times the session has compacted.
    #[cfg(test)]
    pub(crate) fn compactions(&self) -> u64 {
        self.session.compaction_metrics().compactions
    }

    /// The nodes the scratch store holds now.
    #[cfg(test)]
    pub(crate) fn scratch_len(&self) -> usize {
        self.scratch.len()
    }

    /// The evaluator, replacing its scratch store once it holds more than
    /// `nodes`.
    #[cfg(test)]
    pub(crate) const fn bounding_scratch(mut self, nodes: usize) -> Self {
        self.scratch_nodes = nodes;
        self
    }

    /// How many roots are held to the end of the step.
    #[cfg(test)]
    pub(crate) fn roots_held_for_the_step(&self) -> usize {
        self.stepped.len()
    }

    /// How many roots of applications are held until their cells are
    /// dropped.
    #[cfg(test)]
    pub(crate) fn roots_carried(&self) -> usize {
        self.stepped.carried()
    }

    /// Gives up the roots held to the end of the step whose cells were
    /// dropped.
    fn give_up_dropped(&mut self) {
        let dropped = self.stepped.dropped();
        self.release(dropped);
    }

    /// The term and the identity of `C`.
    fn component<C: Component>(&mut self) -> Result<Known, StagedError> {
        if let Some(&found) = self.components.get(C::NAME) {
            return Ok(found);
        }
        let term = self.library.lookup(C::NAME).ok_or(StagedError::Undefined { name: C::NAME })?;
        let identity =
            ComponentIdentity { name: C::NAME, digest: term_digest(self.library.store(), term) };
        let known = Known { term, identity };
        self.components.insert(C::NAME, known);
        Ok(known)
    }

    /// The root of the definition `name` in the session, entered the
    /// first time with its term, which `term` gives.
    fn definition_root(
        &mut self,
        name: &'static str,
        term: impl FnOnce(&Library) -> Option<TermId>,
    ) -> Result<RootId, Ending> {
        if let Some(&root) = self.definitions.get(name) {
            return Ok(root);
        }
        let term = term(&*self.library).ok_or(Ending::Undefined(name))?;
        let root = self.session.enter(self.library.store(), term).map_err(Ending::entering)?;
        self.definitions.insert(name, root);
        Ok(root)
    }

    /// `C` applied to `arguments` by reducing its term in the session; the
    /// root of the application held in `carrying` until the cell is
    /// dropped, if there is one, and otherwise let go of.
    fn reduce<C: Component>(
        &mut self,
        known: Known,
        arguments: &Passed<'_, C>,
        carrying: Option<&TermCell>,
    ) -> Result<(Output<C>, MachineMetrics, Passings), StagedError> {
        let component = known.identity;
        self.give_up_dropped();
        let mut transient = Vec::new();
        let reduced = self.reduce_entered::<C>(known, arguments, &mut transient);
        if let (Some(cell), Ok(_)) = (carrying, &reduced) {
            // The application's root is the last made.
            let applied = transient.pop().expect("the root of the application");
            if let Some(before) = self.stepped.carry(cell, applied) {
                transient.push(before);
            }
        }
        let result = self.conclude::<C>(component, reduced, transient);
        if self.scratch.len() > self.scratch_nodes {
            self.scratch = TermStore::new();
            self.scratch_letters = Letters::default();
        }
        result
    }

    /// The output of an application whose reduction in the session ended
    /// as `reduced`, after letting go of the roots it made, `transient`.
    fn conclude<C: Component>(
        &mut self,
        component: ComponentIdentity,
        reduced: Result<(TermId, MachineMetrics, Passings), Ending>,
        transient: Vec<RootId>,
    ) -> Result<(Output<C>, MachineMetrics, Passings), StagedError> {
        match reduced {
            Err(Ending::Stopped(error)) => {
                // The run is dropped and its root, still a root, released
                // with the rest; what it had forced stays forced.
                let _ = self.session.abandon().unwrap_or_else(|error| broken(&error));
                self.release(transient);
                Err(StagedError::Reduction { component, error: Box::new(error) })
            }
            Err(Ending::Undefined(name)) => {
                self.release(transient);
                Err(StagedError::Undefined { name })
            }
            Err(Ending::Failed(error)) => {
                self.release(transient);
                Err(StagedError::Reduction {
                    component,
                    error: Box::new(NormalizeError::Machine(error)),
                })
            }
            Ok((normal, metrics, passings)) => {
                self.release(transient);
                let output = C::Result::decode(&self.scratch, normal)
                    .map_err(|error| StagedError::Decode { component, error: Box::new(error) })?;
                Ok((output, metrics, passings))
            }
        }
    }

    /// The normal form of `C` applied to `arguments` in the session, with
    /// the roots made for this application alone pushed on `transient`.
    fn reduce_entered<C: Component>(
        &mut self,
        known: Known,
        arguments: &Passed<'_, C>,
        transient: &mut Vec<RootId>,
    ) -> Result<(TermId, MachineMetrics, Passings), Ending> {
        let function = self.definition_root(C::NAME, |_| Some(known.term))?;
        let mut applied = Vec::new();
        C::Arguments::definitions(arguments, &mut |name| applied.push(name));
        for name in applied {
            self.definition_root(name, |library| library.lookup(name))?;
        }
        let mut entering = Entering {
            library: &mut *self.library,
            scratch: &mut self.scratch,
            session: &mut self.session,
            definitions: &self.definitions,
            step: self.step,
            transient,
            stepped: &mut self.stepped,
            scratch_letters: &mut self.scratch_letters,
            library_letters: &mut self.library_letters,
        };
        let entered = C::Arguments::enter(arguments, &mut entering).map_err(Ending::entering)?;
        let roots: Vec<RootId> = entered.iter().map(|entered| entered.root).collect();
        let passings: Vec<Passing> = entered.iter().map(|entered| entered.passing).collect();
        let applied = self.session.apply(function, &roots).map_err(Ending::entering)?;
        transient.push(applied);
        let reduction = self
            .session
            .normalize(applied, self.fuel, ReadBackLimit::UNLIMITED)
            .map_err(|error| match error {
                SessionError::Machine(error) => Ending::Stopped(NormalizeError::Machine(error)),
                other => broken(&other),
            })?;
        match reduction.outcome {
            Outcome::Finished(_) => {}
            Outcome::OutOfFuel(()) => {
                return Err(Ending::Stopped(NormalizeError::OutOfFuel(OutOfFuel {
                    fuel: self.fuel,
                })));
            }
            Outcome::OutOfReadBack(()) => unreachable!("reading back is not limited"),
        }
        let normal = self
            .session
            .read(applied, &mut self.scratch)
            .unwrap_or_else(|error| broken(&error))
            .unwrap_or_else(|| unreachable!("a root normalised has its normal form"));
        Ok((normal, reduction.metrics, Passings::new(&passings)))
    }

    /// Lets go of `roots`.
    fn release(&mut self, roots: Vec<RootId>) {
        for root in roots {
            self.session.release(root).unwrap_or_else(|error| broken(&error));
        }
    }

    /// Lets go of every root held to the end of the step, and begins the
    /// next.
    fn finish(&mut self) {
        let stepped = self.stepped.finish();
        self.release(stepped);
        self.step += 1;
    }
}

/// Why reducing in the session ended without a normal form.
enum Ending {
    /// An argument applies a definition the library lacks.
    Undefined(&'static str),
    /// Entering or applying met a limit of the machine; the session is as
    /// it was.
    Failed(MachineError),
    /// The run stopped, at its fuel or at a limit of the machine, and is
    /// to be abandoned.
    Stopped(NormalizeError),
}

impl Ending {
    /// The ending of a failure to enter or apply.
    fn entering(error: SessionError) -> Self {
        match error {
            SessionError::Machine(error) => Self::Failed(error),
            other => broken(&other),
        }
    }
}

/// A staged evaluator met an error only a broken contract with its session
/// gives: a root released twice, of another session, or a run left busy.
fn broken(error: &SessionError) -> ! {
    panic!("a staged evaluator keeps its session's contract: {error}")
}

impl<P: Policy, O: Observer> Staged<'_, P, O> {
    /// `C` applied to `arguments` as the policy says, the root of its
    /// reduction held in `carrying` if there is a cell, the policy carries
    /// the component's results and it is reduced.
    fn evaluate<C: Component>(
        &mut self,
        arguments: Passed<'_, C>,
        carrying: Option<&TermCell>,
    ) -> Result<Output<C>, StagedError> {
        let known = self.component::<C>()?;
        let component = known.identity;
        let stage = self.policy.stage(&component);
        let carrying =
            carrying.filter(|_| self.policy.carrying(&component, C::CARRYING) == Carrying::Root);
        let mut application = Application {
            component,
            stage,
            descents: self.descents,
            reduction: None,
            passings: None,
        };
        self.observer.entered::<C>(&application, &arguments);
        let output = match stage {
            Stage::Native => native::<C>(arguments),
            Stage::Reduce => {
                let (output, metrics, passings) = self.reduce::<C>(known, &arguments, carrying)?;
                application.reduction = Some(metrics);
                application.passings = Some(passings);
                output
            }
            Stage::Compare => {
                let (reduced, metrics, passings) = self.reduce::<C>(known, &arguments, carrying)?;
                application.reduction = Some(metrics);
                application.passings = Some(passings);
                let computed = native::<C>(arguments);
                if reduced != computed {
                    return Err(StagedError::Disagreement {
                        component,
                        reduced: format!("{reduced:?}"),
                        native: format!("{computed:?}"),
                    });
                }
                reduced
            }
            Stage::Descend => {
                let outside = self.descents;
                self.descents = outside.deeper();
                let output = C::native(self, arguments);
                self.descents = outside;
                output?
            }
        };
        self.observer.finished::<C>(&application, &output);
        Ok(output)
    }
}

impl<P: Policy, O: Observer> Evaluator for Staged<'_, P, O> {
    type Error = StagedError;

    fn apply<C: Component>(&mut self, arguments: Passed<'_, C>) -> Result<Output<C>, StagedError> {
        self.evaluate::<C>(arguments, None)
    }

    /// A reduced application's root is held in `cell` until the cell is
    /// dropped, across the ends of steps, and passed to the application
    /// that takes its result [`Carried`](super::Carried) with the cell, if
    /// the component's results are [carried as roots](Policy::carrying).
    fn apply_carried<C: Component>(
        &mut self,
        arguments: Passed<'_, C>,
        cell: &TermCell,
    ) -> Result<Output<C>, StagedError> {
        self.evaluate::<C>(arguments, Some(cell))
    }

    fn finish_step(&mut self) {
        self.finish();
    }
}
