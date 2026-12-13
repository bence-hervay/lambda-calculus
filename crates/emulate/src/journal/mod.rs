//! The journal of a staged run: one entry for every step, in order, from
//! which any step's application is rebuilt as a term and reduced on its
//! own, and the whole run's term written down at any moment.
//!
//! A run is a straight-line program of component applications,
//! `let v₁ = c₁ x in let v₂ = c₂ v₁ x in …`, and the journal is that
//! program. An entry holds
//!
//! * the kind of step, the policy it ran under, and how its result was
//!   found: natively, by reduction, or both and compared;
//! * its application as a [recipe](RecipeNode): the library's components
//!   by name and the digest of their terms, the values it read, and the
//!   weights of the model by reference to a part of the model's files and
//!   its rows, applied to one another;
//! * its result, a value;
//! * the beta-steps, instructions and steps of reading back its reduction
//!   took, if the run reduced it.
//!
//! A value is kept as its canonical term in binary lambda calculus, found
//! by the term's [`Digest`] and kept once however many steps read or make
//! it; the first entry that made it is where it comes from. As values
//! are found by content, an equal value that an unrelated step made first
//! counts as coming from that step, and the run's term reads it through
//! that step's variable, which reduces to the same. Weights are never
//! copied in, and a component's term never is: a journal grows with the
//! number of applications and the values they pass, never with the size
//! of the terms.
//!
//! An [`Unpacker`] rebuilds an entry's application from the journal, the
//! library and the model's files ([`WeightSource`]) in a store of its own
//! and reduces it, to its normal form or to any beta-step, where the term
//! the machine has reached is read off. It also writes the whole run as
//! one term, the [chain](Unpacker::chain) of its applications bound one
//! after another, and that term [at any beta-step](Unpacker::chain_at) of
//! the run's own strategy: the bindings before it reduced and
//! substituted, the one it falls in partly reduced, the rest as they
//! were.

mod chain;
mod digest;
mod entry;
mod recipe;
#[cfg(test)]
mod tests;
mod unpack;
mod value;

use std::collections::HashMap;

use lambda_reduce::MachineOptions;
use lambda_syntax::blc::{BitLimit, EncodingTooLong};
use lambda_term::{TermId, TermStore};

pub use self::chain::Chain;
pub use self::digest::{Digest, Digester, digest};
pub use self::entry::{Application, Computed, Cost, Entry, EntryIndex};
pub use self::recipe::{
    ComponentId, ComponentRecord, Leaf, ModelPart, NodeIndex, RecipeNode, RowRange, WeightsRef,
};
pub use self::unpack::{Reached, UnpackError, Unpacked, Unpacker, WeightSource};
use self::value::Values;
pub use self::value::{StoredValue, ValueId};

/// The steps of a run, in order, with the values they passed.
#[derive(Clone, Debug)]
pub struct Journal {
    machine: MachineOptions,
    entries: Vec<Entry>,
    nodes: Vec<RecipeNode>,
    components: Vec<ComponentRecord>,
    component_places: HashMap<ComponentRecord, ComponentId>,
    values: Values,
}

/// How large a journal is, in the things it holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct JournalSize {
    /// Entries: one a step.
    pub entries: usize,
    /// Nodes of recipes.
    pub nodes: usize,
    /// Components.
    pub components: usize,
    /// Values.
    pub values: usize,
    /// The bits of all values.
    pub value_bits: u64,
}

impl Journal {
    /// An empty journal of a run whose reductions take place on a machine
    /// made with `machine`.
    #[must_use]
    pub fn new(machine: MachineOptions) -> Self {
        Self {
            machine,
            entries: Vec::new(),
            nodes: Vec::new(),
            components: Vec::new(),
            component_places: HashMap::new(),
            values: Values::default(),
        }
    }

    /// The options of the machine the run reduced on, and an unpacker
    /// reduces on to find the same costs.
    #[must_use]
    pub const fn machine(&self) -> MachineOptions {
        self.machine
    }

    /// The entries, in the order the steps ran.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The entry at `entry`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such entry.
    #[must_use]
    pub fn entry(&self, entry: EntryIndex) -> &Entry {
        &self.entries[entry.index()]
    }

    /// How many entries there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The node at `node`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such node.
    #[must_use]
    pub fn node(&self, node: NodeIndex) -> RecipeNode {
        self.nodes[node.index()]
    }

    /// The nodes of `application`'s recipe, in order, the root last.
    #[must_use]
    pub fn recipe(&self, application: &Application) -> &[RecipeNode] {
        &self.nodes[application.first.index()..=application.root.index()]
    }

    /// The component at `component`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such component.
    #[must_use]
    pub fn component(&self, component: ComponentId) -> &ComponentRecord {
        &self.components[component.index()]
    }

    /// The value at `value`.
    ///
    /// # Panics
    ///
    /// Panics if the journal has no such value.
    #[must_use]
    pub fn value(&self, value: ValueId) -> &StoredValue {
        self.values.get(value)
    }

    /// What the journal holds.
    #[must_use]
    pub fn size(&self) -> JournalSize {
        JournalSize {
            entries: self.entries.len(),
            nodes: self.nodes.len(),
            components: self.components.len(),
            values: self.values.len(),
            value_bits: self.values.bits(),
        }
    }

    /// Records what reducing `entry`'s application costs, as found by
    /// unpacking it after the run, if the run did not reduce it.
    ///
    /// Returns the cost recorded before, if there was one, and keeps it.
    pub fn record_cost(&mut self, entry: EntryIndex, cost: Cost) -> Option<Cost> {
        let recorded = &mut self.entries[entry.index()].cost;
        match *recorded {
            Some(before) => Some(before),
            None => {
                *recorded = Some(cost);
                None
            }
        }
    }

    /// The place of the next node.
    pub(crate) fn next_node(&self) -> NodeIndex {
        NodeIndex::new(self.nodes.len())
    }

    /// Adds a node of the recipe being written.
    pub(crate) fn push_node(&mut self, node: RecipeNode) -> NodeIndex {
        let place = self.next_node();
        self.nodes.push(node);
        place
    }

    /// Forgets the nodes from `first` on: those of a recipe that was not
    /// finished.
    pub(crate) fn truncate_nodes(&mut self, first: NodeIndex) {
        self.nodes.truncate(first.index());
    }

    /// The place of the component `record`, added if it is new.
    pub(crate) fn intern_component(&mut self, record: ComponentRecord) -> ComponentId {
        if let Some(&place) = self.component_places.get(&record) {
            return place;
        }
        let place = ComponentId::new(self.components.len());
        self.components.push(record.clone());
        self.component_places.insert(record, place);
        place
    }

    /// The place of the value `term` of `store`, added if it is new.
    pub(crate) fn intern_value(
        &mut self,
        store: &TermStore,
        term: TermId,
        digester: &mut Digester,
        limit: BitLimit,
    ) -> Result<ValueId, EncodingTooLong> {
        self.values.intern(store, term, digester, limit)
    }

    /// Adds an entry, and notes it as where its result comes from.
    pub(crate) fn push_entry(&mut self, entry: Entry) -> EntryIndex {
        let place = EntryIndex::new(self.entries.len());
        if let Some(application) = entry.application {
            self.values.produced(application.result, place);
        }
        self.entries.push(entry);
        place
    }
}
