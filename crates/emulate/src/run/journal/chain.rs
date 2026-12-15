//! The whole run as one term: the program the run's session of the
//! machine ran, every root it made bound in the order it made it,
//! `(λr₀. (λr₁. … (λf. f a₀ a₁ …) dₙ₋₁ …) d₁) d₀`, and at the end the
//! tuple of the applications' roots.
//!
//! A root is a component's term, entered the first time the component is
//! reduced; a constant, a row of one or an entry of a kept list, entered
//! the first time an application reads it and read by every later one; a
//! value passed to many applications, entered the first time a step reads
//! it and read by the rest of that step; any other argument, entered for
//! its application alone; and an application, the root of its component
//! applied to the roots of its arguments. The journal says which argument
//! reached its reduction how ([`Entry::passings`](super::Entry::passings)),
//! so a value an earlier application returned is written as the session
//! had it: its normal form entered again, or a root held from before. A
//! constant entered for each application that takes it
//! ([`Lifetime::Application`](lambda_library::evaluation::Lifetime)) is
//! passed entered, so each of its rows is bound at each application.
//!
//! A value prepared by a definition of the library is bound as the session
//! made it: the definition's term once, as a component's is, and the
//! definition's binding applied to the value's, at the application the
//! journal says made it ([`Passing::Made`]), read by every later one that
//! passes it as a root held from before; or, for a value entered for its
//! application alone, at that application, with the value bound for it
//! alone. Never a closed term, so the machine reduces it at every binding,
//! as the session did.
//!
//! A value an application returned and the next was passed as that
//! application's root ([`Passing::Returned`]), such as the page a loop
//! shows its text on, is the binding of the latest application before it
//! that returned the value: neither its normal form entered again nor a
//! binding of its own.
//!
//! Only the applications the run reduced are bound: one computed natively
//! or descended into made no root, and its result reaches the
//! applications after it as a value. Reduced whole, the chain takes one
//! beta-step a binding, as the machine puts each root in place before it
//! reads the tuple back, and then what the run's reductions took, one
//! application after another; [`chain_at`](Unpacker::chain_at) counts the
//! run's beta-steps alone. That is exact if the session never collected its
//! whole heap: such a collection may give up a computation that a root
//! entered later starts again
//! ([`CollectionPolicy`](lambda_reduce::CollectionPolicy)), which the
//! chain, one run, keeps, and then the chain takes fewer.

use std::collections::{HashMap, HashSet};

use lambda_library::evaluation::Passing;
use lambda_reduce::{Fuel, Machine, Outcome, ReadBackLimit};
use lambda_term::{Index, NodeLimit, StoreId, TermId, TermStore};

use super::Journal;
use super::entry::{Argument, ComponentId, DefinitionId, EntryIndex, KeptId, NameId, Source};
use super::unpack::{Reached, Sources, UnpackError, Unpacker};
use super::value::ValueId;
use crate::model::Position;

/// The term of a run, at the start or at some beta-step of it.
#[derive(Debug)]
pub struct Chain {
    /// The store that holds it.
    pub store: TermStore,
    /// The term.
    pub term: TermId,
    /// How many roots it binds.
    pub bindings: usize,
    /// The entries whose applications it binds, in order: those the run
    /// reduced.
    pub applications: Vec<EntryIndex>,
    /// How many of them have reached their normal forms by the beta-step
    /// asked for.
    pub finished: usize,
}

/// What a binding of the run's term is defined as.
#[derive(Clone, Debug)]
pub(super) enum Definition {
    /// A component's term.
    Component(ComponentId),
    /// The term of a definition of the library an argument is prepared by.
    Library(&'static str),
    /// An argument, built as an entry rebuilt alone builds it.
    Argument(Argument),
    /// The binding at `function` applied to those at `arguments`.
    Apply { function: usize, arguments: Vec<usize> },
}

/// A root a later application finds again.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Held {
    /// A component's term, or a definition's: the session holds both by
    /// name.
    Definition(&'static str),
    /// A value prepared by a definition: the binding of the application
    /// that made it last.
    Prepared(DefinitionId, Source),
    Constant(NameId),
    Row(NameId, u32),
    Entry(KeptId, u32),
    Kept(KeptId, u32),
    /// A value held to the end of the step at a position.
    Shared(ValueId, Position),
}

/// The bindings of the run's term in order, and the places of the
/// applications among them.
pub(super) struct Plan {
    pub(super) definitions: Vec<Definition>,
    pub(super) applications: Vec<(EntryIndex, usize)>,
}

/// The root that `argument`, passed as a root held from before, is found
/// as again.
fn held(journal: &Journal, argument: Argument, position: Position) -> Result<Held, UnpackError> {
    Ok(match argument {
        Argument::Constant(name) | Argument::Built(name) => Held::Constant(name),
        Argument::Row { matrix, row } => Held::Row(matrix, row),
        Argument::Entry { list, entry } => Held::Entry(list, entry),
        Argument::Kept { list, length } => Held::Kept(list, length),
        Argument::Prepared { by, from } => Held::Prepared(by, from),
        Argument::Value(value) => Held::Shared(value, position),
        Argument::Result(earlier) => {
            let result = journal.entry(earlier).result;
            Held::Shared(result.ok_or(UnpackError::NoResult { entry: earlier })?, position)
        }
    })
}

/// The bindings of a plan so far, and the roots a later application finds
/// again among them.
#[derive(Default)]
struct Planner {
    definitions: Vec<Definition>,
    found: HashMap<Held, usize>,
    /// The binding of the latest application that returned each value.
    returned: HashMap<ValueId, usize>,
}

impl Planner {
    /// A new binding of `definition`.
    fn push(&mut self, definition: Definition) -> usize {
        self.definitions.push(definition);
        self.definitions.len() - 1
    }

    /// A new binding of the definition `by`, bound before, applied to the
    /// binding at `value`.
    fn apply(&mut self, journal: &Journal, by: DefinitionId, value: usize) -> usize {
        let function = self.found[&Held::Definition(journal.definition(by))];
        self.push(Definition::Apply { function, arguments: vec![value] })
    }

    /// The binding held as `key`, made of `definition` the first time.
    fn root(&mut self, key: Held, definition: Definition) -> usize {
        if let Some(&place) = self.found.get(&key) {
            return place;
        }
        let place = self.push(definition);
        self.found.insert(key, place);
        place
    }
}

/// The roots of the run's session in the order it made them.
pub(super) fn plan(journal: &Journal) -> Result<Plan, UnpackError> {
    let mut planner = Planner::default();
    let mut applications = Vec::new();
    for index in 0..journal.len() {
        let place = EntryIndex::new(index);
        let entry = journal.entry(place);
        if entry.cost_in_run.is_none() || entry.result.is_none() {
            continue;
        }
        let arguments = journal.arguments(entry);
        let passings = entry
            .passings
            .filter(|passings| passings.len() == arguments.len())
            .ok_or(UnpackError::NoPassings { entry: place })?;
        let component = Held::Definition(journal.component(entry.component).name);
        let function = planner.root(component, Definition::Component(entry.component));
        // The definitions the arguments are prepared by, before the
        // arguments.
        for argument in arguments {
            if let Argument::Prepared { by, .. } = *argument {
                let name = journal.definition(by);
                planner.root(Held::Definition(name), Definition::Library(name));
            }
        }
        let mut places = Vec::with_capacity(arguments.len());
        for (index, &argument) in arguments.iter().enumerate() {
            let not_made = UnpackError::NotMade { entry: place, argument: index };
            let place = match (passings.get(index), argument) {
                // A prepared value made by an earlier application.
                (Some(Passing::Root), Argument::Prepared { by, from }) => {
                    *planner.found.get(&Held::Prepared(by, from)).ok_or(not_made)?
                }
                // Made now of its definition's binding and its value's,
                // and found by the applications after it.
                (Some(Passing::Made), Argument::Prepared { by, from }) => {
                    let value = held(journal, from.into(), entry.position)?;
                    let value = planner.root(value, Definition::Argument(from.into()));
                    let made = planner.apply(journal, by, value);
                    planner.found.insert(Held::Prepared(by, from), made);
                    made
                }
                // Made for this application alone, of its value entered
                // for it alone.
                (Some(Passing::Entered) | None, Argument::Prepared { by, from }) => {
                    let value = planner.push(Definition::Argument(from.into()));
                    planner.apply(journal, by, value)
                }
                // The binding of the application that returned it.
                (Some(Passing::Returned), Argument::Result(earlier)) => {
                    let result = journal.entry(earlier).result;
                    let result = result.ok_or(UnpackError::NoResult { entry: earlier })?;
                    *planner.returned.get(&result).ok_or(not_made)?
                }
                (Some(Passing::Made | Passing::Returned), _) => return Err(not_made),
                (Some(Passing::Root), _) => {
                    let key = held(journal, argument, entry.position)?;
                    planner.root(key, Definition::Argument(argument))
                }
                (Some(Passing::Entered) | None, _) => planner.push(Definition::Argument(argument)),
            };
            places.push(place);
        }
        let application = planner.push(Definition::Apply { function, arguments: places });
        applications.push((place, application));
        if let Some(result) = entry.result {
            planner.returned.insert(result, application);
        }
    }
    Ok(Plan { definitions: planner.definitions, applications })
}

/// The variable of the binding at place `bound`, seen from inside the
/// first `depth` binders.
fn variable(store: &mut TermStore, depth: usize, bound: usize) -> TermId {
    let index = u32::try_from(depth - 1 - bound).expect("fewer than 2^32 bindings");
    store.var(Index::new(index))
}

/// How many of `applications` the run had finished after `beta_steps`
/// of its own.
fn finished_by(journal: &Journal, applications: &[EntryIndex], beta_steps: u64) -> usize {
    let mut taken = 0_u64;
    applications
        .iter()
        .take_while(|&&entry| {
            let cost = journal.entry(entry).cost_in_run.map_or(0, |cost| cost.beta_steps);
            taken = taken.saturating_add(cost);
            taken <= beta_steps
        })
        .count()
}

/// A machine reducing the run's term, kept between calls.
pub(super) struct PausedRun {
    store: StoreId,
    bindings: u64,
    machine: Machine,
}

impl Unpacker {
    /// At least how many nodes the term of the run takes, before its
    /// constants: its bindings and its tuple, every component once, and
    /// every distinct value it enters.
    ///
    /// # Errors
    ///
    /// Fails if a component is missing from the library, an argument names
    /// the result of an application that has none, or an entry the run
    /// reduced does not say how its arguments reached the reduction.
    pub fn chain_nodes(&self, sources: Sources<'_, '_>) -> Result<u64, UnpackError> {
        let plan = plan(sources.journal)?;
        Self::plan_nodes(sources, &plan)
    }

    /// What [`chain_nodes`](Self::chain_nodes) counts, of `plan`.
    fn plan_nodes(sources: Sources<'_, '_>, plan: &Plan) -> Result<u64, UnpackError> {
        let Sources { journal, library, .. } = sources;
        let count = plan.definitions.len() as u64;
        let mut nodes = 2 * count + plan.applications.len() as u64 + 2;
        let mut values = HashSet::new();
        let mut value_nodes = |value: ValueId| {
            if values.insert(value) { journal.value(value).nodes() } else { 0 }
        };
        let term_nodes = |name: &'static str| {
            let term = library.lookup(name).ok_or(UnpackError::UnknownComponent { name })?;
            let mut seen = lambda_term::TermTable::new();
            lambda_term::traversal::tabulate(library.store(), term, &mut seen, |_, _| ());
            Ok::<u64, UnpackError>(seen.len() as u64)
        };
        for definition in &plan.definitions {
            let extra = match definition {
                Definition::Component(component) => term_nodes(journal.component(*component).name)?,
                Definition::Library(name) => term_nodes(name)?,
                Definition::Argument(argument) => match *argument {
                    Argument::Value(value) => value_nodes(value),
                    Argument::Result(earlier) => {
                        let result = journal.entry(earlier).result;
                        value_nodes(result.ok_or(UnpackError::NoResult { entry: earlier })?)
                    }
                    Argument::Kept { list, length } => {
                        let (_, entries) = journal.kept(list);
                        entries[..length as usize]
                            .iter()
                            .map(|&value| value_nodes(value))
                            .fold(0_u64, u64::saturating_add)
                    }
                    Argument::Entry { list, entry } => {
                        let (_, entries) = journal.kept(list);
                        value_nodes(entries[entry as usize])
                    }
                    Argument::Prepared { from, .. } => {
                        let value = match from {
                            Source::Value(value) => Some(value),
                            Source::Result(earlier) => Some(
                                journal
                                    .entry(earlier)
                                    .result
                                    .ok_or(UnpackError::NoResult { entry: earlier })?,
                            ),
                            Source::Entry { list, entry } => {
                                Some(journal.kept(list).1[entry as usize])
                            }
                            Source::Row { .. } => None,
                        };
                        value.map_or(0, &mut value_nodes).saturating_add(1)
                    }
                    Argument::Constant(_) | Argument::Built(_) | Argument::Row { .. } => 0,
                },
                Definition::Apply { arguments, .. } => arguments.len() as u64,
            };
            nodes = nodes.saturating_add(extra);
        }
        Ok(nodes)
    }

    /// The run's term built in `store`: its term, how many roots it binds,
    /// and the entries whose applications it binds.
    fn build_chain(
        &mut self,
        sources: Sources<'_, '_>,
        limit: NodeLimit,
        store: &mut TermStore,
    ) -> Result<(TermId, usize, Vec<EntryIndex>), UnpackError> {
        let plan = plan(sources.journal)?;
        let nodes = Self::plan_nodes(sources, &plan)?;
        if !limit.allows(nodes) {
            return Err(UnpackError::ChainTooLarge { nodes, limit });
        }
        let start = store.len() as u64;
        let count = plan.definitions.len();
        let mut definitions = Vec::with_capacity(count);
        for (place, definition) in plan.definitions.iter().enumerate() {
            let term = match definition {
                Definition::Component(component) => {
                    self.component_term(sources, *component, store)?
                }
                Definition::Library(name) => self.definition_term(sources, name, store)?,
                Definition::Argument(argument) => self.argument_term(sources, *argument, store)?,
                Definition::Apply { function, arguments } => {
                    let function = variable(store, place, *function);
                    let arguments: Vec<TermId> =
                        arguments.iter().map(|&bound| variable(store, place, bound)).collect();
                    store.app_many(function, arguments)
                }
            };
            definitions.push(term);
            let nodes = store.len() as u64 - start;
            if !limit.allows(nodes) {
                return Err(UnpackError::ChainTooLarge { nodes, limit });
            }
        }
        // The tuple of the applications, under the binders and its own.
        let function = store.var(Index::new(0));
        let arguments: Vec<TermId> =
            plan.applications.iter().map(|&(_, place)| variable(store, count + 1, place)).collect();
        let tuple = store.app_many(function, arguments);
        let mut term = store.abs(tuple);
        for definition in definitions.into_iter().rev() {
            let body = store.abs(term);
            term = store.app(body, definition);
        }
        let applications = plan.applications.into_iter().map(|(entry, _)| entry).collect();
        Ok((term, count, applications))
    }

    /// The term of the run: every root its session made bound in order,
    /// and at the end the tuple `λf. f a₀ a₁ …` of the applications the
    /// run reduced, whose normal form is
    /// [`chain_result`](Self::chain_result).
    ///
    /// # Errors
    ///
    /// Fails, having built nothing, if what [`chain_nodes`](Self::chain_nodes)
    /// counts passes `limit`, and, having built at most one binding past
    /// it, if the constants the bindings hold take the store past it; where
    /// [`chain_nodes`](Self::chain_nodes) does; and where
    /// [`unpack`](Self::unpack) does.
    pub fn chain(
        &mut self,
        sources: Sources<'_, '_>,
        limit: NodeLimit,
    ) -> Result<Chain, UnpackError> {
        let mut store = TermStore::new();
        let (term, bindings, applications) = self.build_chain(sources, limit, &mut store)?;
        Ok(Chain { store, term, bindings, applications, finished: 0 })
    }

    /// The term of the run after `beta_steps` beta-steps of the run: the
    /// machine's state, read off as its shared form within `limit` nodes,
    /// once it has put every root in place and taken that many steps
    /// more. At no steps it is [`chain`](Self::chain); from what the run
    /// took on, it is the result.
    ///
    /// # Errors
    ///
    /// Fails where [`chain`](Self::chain) and the machine do.
    pub fn chain_at(
        &mut self,
        sources: Sources<'_, '_>,
        limit: NodeLimit,
        beta_steps: u64,
    ) -> Result<Chain, UnpackError> {
        let mut chain = self.chain(sources, limit)?;
        if beta_steps > 0 {
            let options = self.normalizer.options();
            let mut machine = Machine::new(&chain.store, chain.term, options)?;
            let steps = (chain.bindings as u64).saturating_add(beta_steps);
            machine.run(&mut chain.store, Fuel::steps(steps), ReadBackLimit::UNLIMITED)?;
            chain.term = machine.shared_form(&mut chain.store, limit)?.term();
            chain.finished = finished_by(sources.journal, &chain.applications, beta_steps);
        }
        Ok(chain)
    }

    /// The term of the run after `beta_steps` beta-steps of the run, as
    /// [`chain_at`](Self::chain_at) gives it, built in `store`, where a
    /// diagram can be drawn of it. The machine is kept between calls: a
    /// call at as many steps as the last or more, in the same store, goes
    /// on from where the last stopped, so that frames at increasing
    /// beta-steps cost the steps between them; any other builds the term
    /// again.
    ///
    /// # Errors
    ///
    /// Fails where [`chain_at`](Self::chain_at) does.
    pub fn run_term_at(
        &mut self,
        sources: Sources<'_, '_>,
        beta_steps: u64,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<Reached, UnpackError> {
        let reusable = self.paused_run.as_ref().is_some_and(|paused| {
            paused.store == store.identity()
                && paused.machine.metrics().beta_steps <= paused.bindings.saturating_add(beta_steps)
        });
        let mut paused = match self.paused_run.take() {
            Some(paused) if reusable => paused,
            _ => {
                let (term, bindings, _) = self.build_chain(sources, limit, store)?;
                let machine = Machine::new(store, term, self.normalizer.options())?;
                PausedRun { store: store.identity(), bindings: bindings as u64, machine }
            }
        };
        let target = paused.bindings.saturating_add(beta_steps);
        let taken = paused.machine.metrics().beta_steps;
        let outcome =
            paused.machine.run(store, Fuel::steps(target - taken), ReadBackLimit::UNLIMITED);
        let reached = outcome.and_then(|outcome| {
            let form = paused.machine.shared_form(store, limit)?;
            let run = paused.machine.metrics().beta_steps.saturating_sub(paused.bindings);
            Ok(Reached {
                term: form.term(),
                nodes: form.nodes(),
                beta_steps: run,
                finished: matches!(outcome, Outcome::Finished(_)),
            })
        });
        self.paused_run = Some(paused);
        Ok(reached?)
    }

    /// The normal form of the run's term in `store`: the tuple
    /// `λf. f r₀ r₁ …` of the results of every application the run
    /// reduced, each as [`value_term`](Self::value_term) makes it, so that
    /// a result the journal replays is made again by reducing the
    /// application that gave it.
    ///
    /// # Errors
    ///
    /// Fails where [`value_term`](Self::value_term) does, with an error
    /// that names the entry whose result could not be made again.
    pub fn chain_result(
        &mut self,
        sources: Sources<'_, '_>,
        store: &mut TermStore,
    ) -> Result<TermId, UnpackError> {
        let journal = sources.journal;
        let mut results = Vec::new();
        for index in 0..journal.len() {
            let entry = journal.entry(EntryIndex::new(index));
            if let Some(result) = entry.cost_in_run.and(entry.result) {
                results.push(self.value_term(sources, result, store)?);
            }
        }
        let function = store.var(Index::new(0));
        let tuple = store.app_many(function, results);
        Ok(store.abs(tuple))
    }
}
