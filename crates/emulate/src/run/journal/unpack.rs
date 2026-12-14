//! Rebuilding an entry's application from the journal, the library and
//! the run's constants, and reducing it on its own: to its normal form,
//! or to any beta-step, where the term the machine has reached is read
//! off.

use std::fmt;

use lambda_library::Library;
use lambda_library::encoding::scott::Constructors;
use lambda_reduce::{
    Fuel, Machine, MachineError, MachineOptions, Normalizer, Outcome, ReadBackLimit,
};
use lambda_term::{Importer, NodeLimit, StoreId, TermDigest, TermId, TermStore, term_digest};

use super::Journal;
use super::chain::PausedRun;
use super::entry::{Argument, ComponentId, Cost, EntryIndex};
use super::held::{HeldError, HeldTable};
use super::value::ValueId;

/// The fuel of reducing an application again to make its replayed
/// result.
const REPLAY_FUEL: Fuel = Fuel::DEFAULT;

/// The constructors of the library's lists, the empty list and a cell:
/// what a kept list is rebuilt with from the terms of its entries.
const LIST: Constructors<'static> = Constructors::new(&[0, 2]);

/// What stops an entry from being rebuilt or reduced.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum UnpackError {
    /// The library has no definition of the component the entry applied,
    /// or of a definition it prepared an argument by.
    UnknownComponent {
        /// Its name.
        name: &'static str,
    },
    /// The library's definition of the component is not the term the run
    /// applied.
    ComponentChanged {
        /// Its name.
        name: &'static str,
        /// The digest of the term the run applied.
        recorded: TermDigest,
        /// The digest of the library's term now.
        found: TermDigest,
    },
    /// The entry did not finish in the run, so it has no result to reach.
    Unfinished {
        /// The entry.
        entry: EntryIndex,
    },
    /// An argument is the result of an entry that did not finish.
    NoResult {
        /// The entry whose result it is.
        entry: EntryIndex,
    },
    /// A held constant's term could not be built.
    Held(HeldError),
    /// The machine failed.
    Machine(MachineError),
    /// The application reduced to something other than the result the run
    /// recorded.
    Differs {
        /// The entry.
        entry: EntryIndex,
    },
    /// Reducing the application that gave a replayed result ran out of
    /// fuel before it made the result again.
    ReplayOutOfFuel {
        /// The application.
        entry: EntryIndex,
    },
    /// The term of the whole run takes more nodes than the limit.
    ChainTooLarge {
        /// At least how many nodes it takes.
        nodes: u64,
        /// The limit.
        limit: NodeLimit,
    },
    /// An entry the run reduced does not say how each of its arguments
    /// reached the reduction, so the run's term cannot bind it as the run
    /// did.
    NoPassings {
        /// The entry.
        entry: EntryIndex,
    },
    /// An argument of an entry the run reduced is passed as a value
    /// prepared by a definition and held, which no earlier application
    /// made, or as made by the entry, though no definition prepares it, or
    /// as the root of an application that returned it, which no earlier
    /// application the run reduced did.
    NotMade {
        /// The entry.
        entry: EntryIndex,
        /// The argument, counted from zero.
        argument: usize,
    },
}

impl fmt::Display for UnpackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownComponent { name } => {
                write!(formatter, "the library has no component `{name}`")
            }
            Self::ComponentChanged { name, recorded, found } => write!(
                formatter,
                "the library's `{name}` is {found}, not the {recorded} the run applied"
            ),
            Self::Unfinished { entry } => {
                write!(formatter, "entry {} did not finish in the run", entry.index())
            }
            Self::NoResult { entry } => write!(
                formatter,
                "an argument is the result of entry {}, which did not finish",
                entry.index()
            ),
            Self::Held(error) => error.fmt(formatter),
            Self::Machine(error) => error.fmt(formatter),
            Self::Differs { entry } => write!(
                formatter,
                "entry {} reduces to something other than its recorded result",
                entry.index()
            ),
            Self::ReplayOutOfFuel { entry } => write!(
                formatter,
                "entry {} did not make its result again within {} beta-steps",
                entry.index(),
                REPLAY_FUEL.get()
            ),
            Self::ChainTooLarge { nodes, limit } => write!(
                formatter,
                "the term of the run takes at least {nodes} nodes, more than the {} allowed",
                limit.get()
            ),
            Self::NoPassings { entry } => write!(
                formatter,
                "entry {} does not say how its arguments reached its reduction",
                entry.index()
            ),
            Self::NotMade { entry, argument } => write!(
                formatter,
                "argument {argument} of entry {} is passed as a prepared value no application \
                 made, as made though nothing prepares it, or as returned by an application \
                 the run did not reduce",
                entry.index()
            ),
        }
    }
}

impl std::error::Error for UnpackError {}

impl From<HeldError> for UnpackError {
    fn from(error: HeldError) -> Self {
        Self::Held(error)
    }
}

impl From<MachineError> for UnpackError {
    fn from(error: MachineError) -> Self {
        Self::Machine(error)
    }
}

/// What reducing an entry alone came to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Checked {
    /// It reached the recorded result, at this cost.
    Agrees(Cost),
    /// The fuel ran out first, at this cost.
    OutOfFuel(Cost),
}

/// The term an entry's reduction has reached at a beta-step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reached {
    /// The term, as its shared form: every binding the machine keeps
    /// written once.
    pub term: TermId,
    /// The nodes building it took.
    pub nodes: u64,
    /// The beta-steps taken: those asked for, or fewer if the reduction
    /// finished first.
    pub beta_steps: u64,
    /// Whether the reduction has finished: the term is the normal form.
    pub finished: bool,
}

/// What an entry is rebuilt from: the journal, the library whose
/// components it applied, and the run's constants by name.
#[derive(Clone, Copy, Debug)]
pub struct Sources<'s, 'h> {
    /// The journal.
    pub journal: &'s Journal,
    /// The library.
    pub library: &'s Library,
    /// The constants.
    pub held: &'s HeldTable<'h>,
}

/// A machine stopped part of the way through an entry, to go on from.
struct Paused {
    entry: EntryIndex,
    store: StoreId,
    machine: Machine,
}

/// Rebuilds entries of a journal and reduces them, each on its own: one
/// normalizer for whole reductions, and one machine kept across the
/// pauses of the entry last asked for at a beta-step, and one of the
/// run's term, so that asking for later and later beta-steps of either
/// goes on where it stopped.
pub struct Unpacker {
    pub(super) normalizer: Normalizer,
    importer: Importer,
    paused: Option<Paused>,
    pub(super) paused_run: Option<PausedRun>,
}

impl fmt::Debug for Unpacker {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Unpacker")
            .field("paused", &self.paused.as_ref().map(|paused| paused.entry))
            .field("paused_run", &self.paused_run.is_some())
            .finish_non_exhaustive()
    }
}

impl Unpacker {
    /// An unpacker whose machines are made with `options`: those of the
    /// run, to find its costs.
    #[must_use]
    pub fn new(options: MachineOptions) -> Self {
        Self {
            normalizer: Normalizer::new(options),
            importer: Importer::default(),
            paused: None,
            paused_run: None,
        }
    }

    /// The application of `entry`, built in `store`: its component from
    /// the library, checked against the term the run applied, applied to
    /// its arguments rebuilt from the journal and the constants.
    ///
    /// # Errors
    ///
    /// Fails if the library's component is missing or changed, an argument
    /// is the result of an entry that did not finish or a row of a held
    /// matrix, or a held constant is missing or cannot be built.
    pub fn unpack(
        &mut self,
        sources: Sources<'_, '_>,
        entry: EntryIndex,
        store: &mut TermStore,
    ) -> Result<TermId, UnpackError> {
        let recorded = sources.journal.entry(entry);
        let component = self.component_term(sources, recorded.component, store)?;
        let mut arguments = Vec::with_capacity(recorded.arguments.count as usize);
        for &argument in sources.journal.arguments(recorded) {
            arguments.push(self.argument_term(sources, argument, store)?);
        }
        Ok(store.app_many(component, arguments))
    }

    /// The term of `component` from the library, imported into `store`,
    /// if it is the term the run applied.
    pub(super) fn component_term(
        &mut self,
        sources: Sources<'_, '_>,
        component: ComponentId,
        store: &mut TermStore,
    ) -> Result<TermId, UnpackError> {
        let Sources { journal, library, .. } = sources;
        let identity = journal.component(component);
        let name = identity.name;
        let term = library.lookup(name).ok_or(UnpackError::UnknownComponent { name })?;
        let found = term_digest(library.store(), term);
        if found != identity.digest {
            return Err(UnpackError::ComponentChanged { name, recorded: identity.digest, found });
        }
        Ok(self.importer.import(library.store(), term, store))
    }

    /// The term of `argument` in `store`: a value's canonical term, a held
    /// constant's or row's as the held table builds it, a kept list of
    /// the values the journal keeps for it.
    pub(super) fn argument_term(
        &mut self,
        sources: Sources<'_, '_>,
        argument: Argument,
        store: &mut TermStore,
    ) -> Result<TermId, UnpackError> {
        let Sources { journal, held, .. } = sources;
        Ok(match argument {
            Argument::Value(value) => self.value_term(sources, value, store)?,
            Argument::Result(earlier) => {
                let value = journal
                    .entry(earlier)
                    .result
                    .ok_or(UnpackError::NoResult { entry: earlier })?;
                self.value_term(sources, value, store)?
            }
            Argument::Constant(name) | Argument::Built(name) => {
                held.term(journal.name(name), store)?
            }
            Argument::Kept { list, length } => {
                let (_, entries) = journal.kept(list);
                let mut list = LIST.construct(0, &[], store);
                for value in entries[..length as usize].iter().rev() {
                    let head = self.value_term(sources, *value, store)?;
                    list = LIST.construct(1, &[head, list], store);
                }
                list
            }
            Argument::Row { matrix, row } => {
                held.row_term(journal.name(matrix), row as usize, store)?
            }
            Argument::Entry { list, entry } => {
                let (_, entries) = journal.kept(list);
                self.value_term(sources, entries[entry as usize], store)?
            }
            Argument::Prepared { by, from } => {
                let definition = self.definition_term(sources, journal.definition(by), store)?;
                let value = self.argument_term(sources, from.into(), store)?;
                store.app(definition, value)
            }
        })
    }

    /// The term of `value` in `store`: decoded, if the journal keeps it;
    /// if it is replayed, made again by rebuilding the application that
    /// gave it and reducing it, which reduces no more applications than
    /// [`StoredValue::replays`](super::StoredValue::replays) says.
    ///
    /// # Errors
    ///
    /// Fails where [`unpack`](Self::unpack) fails on the application that
    /// gave a replayed value, if the machine fails or runs out of fuel on
    /// it, and with [`UnpackError::Differs`] if it reduces to another
    /// term.
    pub fn value_term(
        &mut self,
        sources: Sources<'_, '_>,
        value: ValueId,
        store: &mut TermStore,
    ) -> Result<TermId, UnpackError> {
        let stored = sources.journal.value(value);
        if let Some(term) = stored.term(store) {
            return Ok(term);
        }
        let entry = stored.producer().expect("the journal notes who made a value it replays");
        let application = self.unpack(sources, entry, store)?;
        let reduction =
            self.normalizer.normalize(store, application, REPLAY_FUEL, ReadBackLimit::DEFAULT)?;
        match reduction.outcome {
            Outcome::Finished(normal) if term_digest(store, normal) == stored.digest() => {
                Ok(normal)
            }
            Outcome::Finished(_) => Err(UnpackError::Differs { entry }),
            Outcome::OutOfFuel(_) | Outcome::OutOfReadBack(_) => {
                Err(UnpackError::ReplayOutOfFuel { entry })
            }
        }
    }

    /// The term of the library's definition `name`, imported into
    /// `store`.
    pub(super) fn definition_term(
        &mut self,
        sources: Sources<'_, '_>,
        name: &'static str,
        store: &mut TermStore,
    ) -> Result<TermId, UnpackError> {
        let library = sources.library;
        let term = library.lookup(name).ok_or(UnpackError::UnknownComponent { name })?;
        Ok(self.importer.import(library.store(), term, store))
    }

    /// Rebuilds `entry`, reduces it alone with `fuel`, and checks it
    /// reaches the result the run recorded; records what that cost alone
    /// in the journal.
    ///
    /// # Errors
    ///
    /// Fails where [`unpack`](Self::unpack) fails, if the entry did not
    /// finish in the run, if the machine fails, and with
    /// [`UnpackError::Differs`] if the normal form is not the recorded
    /// result.
    pub fn check(
        &mut self,
        journal: &mut Journal,
        library: &Library,
        held: &HeldTable<'_>,
        entry: EntryIndex,
        fuel: Fuel,
    ) -> Result<Checked, UnpackError> {
        let result = journal.entry(entry).result.ok_or(UnpackError::Unfinished { entry })?;
        let mut store = TermStore::new();
        let sources = Sources { journal, library, held };
        let application = self.unpack(sources, entry, &mut store)?;
        let reduction =
            self.normalizer.normalize(&mut store, application, fuel, ReadBackLimit::DEFAULT)?;
        let cost = Cost::of(&reduction.metrics);
        match reduction.outcome {
            Outcome::Finished(normal) => {
                let recorded = journal.value(result);
                let agrees = match recorded.term(&mut store) {
                    Some(term) => normal == term,
                    None => term_digest(&store, normal) == recorded.digest(),
                };
                if !agrees {
                    return Err(UnpackError::Differs { entry });
                }
                journal.record_cost_alone(entry, cost);
                Ok(Checked::Agrees(cost))
            }
            Outcome::OutOfFuel(_) | Outcome::OutOfReadBack(_) => Ok(Checked::OutOfFuel(cost)),
        }
    }

    /// The term `entry`'s reduction alone has reached after `beta_steps`
    /// beta-steps, built in `store` as the machine's shared form if it
    /// takes no more than `limit` nodes. The machine is kept: asking for a
    /// later beta-step of the same entry in the same store goes on from
    /// where it stopped.
    ///
    /// # Errors
    ///
    /// Fails where [`unpack`](Self::unpack) fails, and where the machine
    /// does: with [`MachineError::TooManyNodes`] if the term takes more
    /// than `limit` nodes, when nothing is built and the machine is kept.
    pub fn term_at(
        &mut self,
        sources: Sources<'_, '_>,
        entry: EntryIndex,
        beta_steps: u64,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<Reached, UnpackError> {
        let reusable = self.paused.as_ref().is_some_and(|paused| {
            paused.entry == entry
                && paused.store == store.identity()
                && paused.machine.metrics().beta_steps <= beta_steps
        });
        let mut paused = match self.paused.take() {
            Some(paused) if reusable => paused,
            _ => {
                let application = self.unpack(sources, entry, store)?;
                let machine = Machine::new(store, application, self.normalizer.options())?;
                Paused { entry, store: store.identity(), machine }
            }
        };
        let taken = paused.machine.metrics().beta_steps;
        let outcome =
            paused.machine.run(store, Fuel::steps(beta_steps - taken), ReadBackLimit::UNLIMITED);
        let reached = outcome.and_then(|outcome| {
            let form = paused.machine.shared_form(store, limit)?;
            Ok(Reached {
                term: form.term(),
                nodes: form.nodes(),
                beta_steps: paused.machine.metrics().beta_steps,
                finished: matches!(outcome, Outcome::Finished(_)),
            })
        });
        self.paused = Some(paused);
        Ok(reached?)
    }
}
