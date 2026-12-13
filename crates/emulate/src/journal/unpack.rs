//! Unpacking an entry: its application rebuilt as a term from the
//! journal, the library and the model's files, and reduced on its own.

use std::collections::HashMap;
use std::fmt;

use lambda_library::Library;
use lambda_library::cost::NodeLimit;
use lambda_reduce::{Fuel, MachineError, MachineOptions, Normalizer, Outcome, ReadBackLimit};
use lambda_term::{Importer, TermId, TermStore};

use super::Journal;
use super::digest::{Digest, Digester};
use super::entry::{Application, Cost, EntryIndex};
use super::recipe::{ComponentId, Leaf, RecipeNode, WeightsRef};
use super::value::ValueId;

/// The model's files, as far as a step reads them: the terms of weights
/// that a journal names by reference.
pub trait WeightSource {
    /// The canonical term of `weights` in `store`: the term the run built
    /// for them.
    ///
    /// # Errors
    ///
    /// Fails with [`UnpackError::NoWeights`] if the source does not hold
    /// them, and with [`UnpackError::WeightsTooLarge`] if their term would
    /// take more nodes than the source allows.
    fn weights(&self, weights: WeightsRef, store: &mut TermStore) -> Result<TermId, UnpackError>;

    /// At most how many nodes the term of `weights` takes in a store: by
    /// default, how many it takes built alone in a store of its own,
    /// which is built and dropped.
    ///
    /// # Errors
    ///
    /// Fails where [`weights`](Self::weights) does.
    fn nodes(&self, weights: WeightsRef) -> Result<u64, UnpackError> {
        let mut store = TermStore::new();
        self.weights(weights, &mut store)?;
        Ok(store.len() as u64)
    }
}

/// Sources asked in turn: the weights come from the first that holds
/// them. No source at all holds none, for a run that read no weights.
impl<const N: usize> WeightSource for [&dyn WeightSource; N] {
    fn weights(&self, weights: WeightsRef, store: &mut TermStore) -> Result<TermId, UnpackError> {
        for source in self {
            match source.weights(weights, store) {
                Err(UnpackError::NoWeights { .. }) => {}
                found => return found,
            }
        }
        Err(UnpackError::NoWeights { weights })
    }

    fn nodes(&self, weights: WeightsRef) -> Result<u64, UnpackError> {
        for source in self {
            match source.nodes(weights) {
                Err(UnpackError::NoWeights { .. }) => {}
                found => return found,
            }
        }
        Err(UnpackError::NoWeights { weights })
    }
}

/// What stops an entry from being unpacked or reduced.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum UnpackError {
    /// The entry is of a kind that has no term yet, and ran natively
    /// without an application.
    NoApplication {
        /// The entry.
        entry: EntryIndex,
    },
    /// The library has no definition of a component the run used.
    UnknownComponent {
        /// Its name.
        name: String,
    },
    /// The library's definition of a component is not the term the run
    /// used.
    ComponentChanged {
        /// Its name.
        name: String,
        /// The digest of the term the run used.
        recorded: Digest,
        /// The digest of the library's term now.
        found: Digest,
    },
    /// No source holds weights the run read.
    NoWeights {
        /// The weights.
        weights: WeightsRef,
    },
    /// The term of weights would take more nodes than its source allows.
    WeightsTooLarge {
        /// The weights.
        weights: WeightsRef,
        /// The nodes it may take.
        nodes: u64,
        /// The limit.
        limit: NodeLimit,
    },
    /// The machine failed.
    Machine(MachineError),
    /// The term of the whole run may take more nodes than the limit.
    ChainTooLarge {
        /// At most how many nodes it takes.
        nodes: u64,
        /// The limit.
        limit: NodeLimit,
    },
    /// The cost of an entry before the beta-step asked for is not known:
    /// the run did not reduce it, and it has not been unpacked and its
    /// cost [recorded](Journal::record_cost) since.
    CostUnknown {
        /// The entry.
        entry: EntryIndex,
    },
}

impl fmt::Display for UnpackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoApplication { entry } => {
                write!(
                    formatter,
                    "entry {} has no application: its kind has no term",
                    entry.index()
                )
            }
            Self::UnknownComponent { name } => {
                write!(formatter, "the library has no component `{name}`")
            }
            Self::ComponentChanged { name, recorded, found } => write!(
                formatter,
                "the library's `{name}` is {found}, not the {recorded} the run used"
            ),
            Self::NoWeights { weights } => write!(formatter, "no source holds the {weights}"),
            Self::WeightsTooLarge { weights, nodes, limit } => write!(
                formatter,
                "the term of the {weights} may take {nodes} nodes, more than the {} allowed",
                limit.get()
            ),
            Self::Machine(error) => write!(formatter, "the machine failed: {error}"),
            Self::ChainTooLarge { nodes, limit } => write!(
                formatter,
                "the term of the run may take {nodes} nodes, more than the {} allowed",
                limit.get()
            ),
            Self::CostUnknown { entry } => write!(
                formatter,
                "what entry {} costs is not known: it was not reduced",
                entry.index()
            ),
        }
    }
}

impl std::error::Error for UnpackError {}

impl From<MachineError> for UnpackError {
    fn from(error: MachineError) -> Self {
        Self::Machine(error)
    }
}

/// An entry's application, built in a store of its own.
#[derive(Debug)]
pub struct Unpacked {
    /// The store.
    pub store: TermStore,
    /// The application.
    pub application: TermId,
}

/// Where a reduction of an unpacked application stopped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reached {
    /// At its normal form.
    Finished {
        /// The normal form.
        normal_form: TermId,
        /// What it cost.
        cost: Cost,
    },
    /// At the fuel's end, at a term between the application and its
    /// normal form.
    Paused {
        /// The term the machine had reached.
        term: TermId,
        /// What it had cost.
        cost: Cost,
    },
}

/// The terms of the leaves of one store, each built once.
#[derive(Default)]
pub(super) struct Leaves {
    components: HashMap<ComponentId, TermId>,
    values: HashMap<ValueId, TermId>,
    weights: HashMap<WeightsRef, TermId>,
}

/// Rebuilds and reduces the applications of journals, keeping its machine
/// and its tables from one to the next.
#[derive(Debug)]
pub struct Unpacker {
    pub(super) normalizer: Normalizer,
    library_digests: Digester,
    importer: Importer,
}

impl Unpacker {
    /// An unpacker that reduces on a machine made with `machine`: those
    /// of the journal, [`Journal::machine`], to find the costs the run
    /// found.
    #[must_use]
    pub fn new(machine: MachineOptions) -> Self {
        Self {
            normalizer: Normalizer::new(machine),
            library_digests: Digester::new(),
            importer: Importer::new(),
        }
    }

    /// The application of `entry`, rebuilt in a store of its own from
    /// `journal`, the components of `library` and the weights of
    /// `weights`.
    ///
    /// # Errors
    ///
    /// Fails if the entry has no application, if a component the run used
    /// is missing from the library or has changed, or if the source cannot
    /// give weights the run read.
    pub fn unpack(
        &mut self,
        journal: &Journal,
        entry: EntryIndex,
        library: &Library,
        weights: &dyn WeightSource,
    ) -> Result<Unpacked, UnpackError> {
        let application =
            journal.entry(entry).application.ok_or(UnpackError::NoApplication { entry })?;
        let mut store = TermStore::new();
        let mut leaves = Leaves::default();
        let term = self.build(
            journal,
            &application,
            &mut store,
            library,
            weights,
            &mut leaves,
            &mut |_, _| None,
        )?;
        Ok(Unpacked { store, application: term })
    }

    /// Reduces `unpacked`'s application by at most `fuel` beta-steps,
    /// from the start: to its normal form, or to the term the machine has
    /// reached when the fuel runs out.
    ///
    /// # Errors
    ///
    /// Fails if the machine does.
    pub fn reduce(&mut self, unpacked: &mut Unpacked, fuel: Fuel) -> Result<Reached, UnpackError> {
        let store = &mut unpacked.store;
        let reduction = self.normalizer.normalize(
            store,
            unpacked.application,
            fuel,
            ReadBackLimit::UNLIMITED,
        )?;
        let cost = Cost::of(&reduction.metrics);
        match reduction.outcome {
            Outcome::Finished(normal_form) => Ok(Reached::Finished { normal_form, cost }),
            Outcome::OutOfFuel(mut machine) | Outcome::OutOfReadBack(mut machine) => {
                let snapshot = machine.snapshot(store)?;
                Ok(Reached::Paused { term: snapshot.term, cost })
            }
        }
    }

    /// The term of an application's recipe in `store`, with the value
    /// leaves that `substitute` gives a term for replaced by it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        &mut self,
        journal: &Journal,
        application: &Application,
        store: &mut TermStore,
        library: &Library,
        weights: &dyn WeightSource,
        leaves: &mut Leaves,
        substitute: &mut dyn FnMut(ValueId, &mut TermStore) -> Option<TermId>,
    ) -> Result<TermId, UnpackError> {
        let first = application.first.index();
        let mut terms: Vec<TermId> = Vec::new();
        for &node in journal.recipe(application) {
            let term = match node {
                RecipeNode::Leaf(Leaf::Component(component)) => {
                    self.component(journal, component, store, library, leaves)?
                }
                RecipeNode::Leaf(Leaf::Value(value)) => match substitute(value, store) {
                    Some(term) => term,
                    None => Self::value(journal, value, store, leaves),
                },
                RecipeNode::Leaf(Leaf::Weights(reference)) => {
                    match leaves.weights.get(&reference) {
                        Some(&term) => term,
                        None => {
                            let term = weights.weights(reference, store)?;
                            leaves.weights.insert(reference, term);
                            term
                        }
                    }
                }
                RecipeNode::Apply { function, argument } => {
                    store.app(terms[function.index() - first], terms[argument.index() - first])
                }
            };
            terms.push(term);
        }
        Ok(*terms.last().expect("a recipe ends with its root"))
    }

    /// The term of `component` in `store`, checked against the digest the
    /// run recorded.
    fn component(
        &mut self,
        journal: &Journal,
        component: ComponentId,
        store: &mut TermStore,
        library: &Library,
        leaves: &mut Leaves,
    ) -> Result<TermId, UnpackError> {
        if let Some(&term) = leaves.components.get(&component) {
            return Ok(term);
        }
        let record = journal.component(component);
        let term = library
            .lookup(&record.name)
            .ok_or_else(|| UnpackError::UnknownComponent { name: record.name.clone() })?;
        let found = self.library_digests.digest(library.store(), term);
        if found != record.digest {
            return Err(UnpackError::ComponentChanged {
                name: record.name.clone(),
                recorded: record.digest,
                found,
            });
        }
        let term = self.importer.import(library.store(), term, store);
        leaves.components.insert(component, term);
        Ok(term)
    }

    /// The term of `value` in `store`.
    pub(super) fn value(
        journal: &Journal,
        value: ValueId,
        store: &mut TermStore,
        leaves: &mut Leaves,
    ) -> TermId {
        *leaves.values.entry(value).or_insert_with(|| journal.value(value).term(store))
    }
}
