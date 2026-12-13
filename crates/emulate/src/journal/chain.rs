//! The whole run as one term: its applications bound one after another,
//! `(λv₀. (λv₁. … (λf. f v₀ v₁ …) eₙ₋₁ …) e₁) e₀`, each `eₖ` reading the
//! results of the bindings before it through their variables.
//!
//! Reduced whole, the chain costs fewer beta-steps than its bindings
//! reduced one at a time, as the run reduced them: on stories260K's integer
//! pass about three for every four, as the machine shares between bindings
//! work that each repeats when it is reduced alone. Its beta-time, what
//! [`chain_at`](Unpacker::chain_at) counts, is the run's: the bindings'
//! own costs, one after another.

use std::collections::HashMap;
use std::collections::hash_map::Entry as Slot;

use lambda_library::Library;
use lambda_reduce::{Fuel, Outcome, ReadBackLimit};
use lambda_term::{Index, NodeLimit, TermId, TermStore};

use super::Journal;
use super::entry::{Application, EntryIndex};
use super::recipe::{ComponentId, Leaf, RecipeNode};
use super::unpack::{Leaves, UnpackError, Unpacker, WeightSource};

/// The term of a run, at the start or at some beta-step of it.
#[derive(Debug)]
pub struct Chain {
    /// The store that holds it.
    pub store: TermStore,
    /// The term.
    pub term: TermId,
    /// The entries it binds, in order: those with an application.
    pub bindings: Vec<EntryIndex>,
    /// How many of them are reduced and substituted: all those before
    /// the beta-step asked for.
    pub finished: usize,
}

/// The bindings of a journal and the place of each among them.
fn bindings(journal: &Journal) -> (Vec<(EntryIndex, Application)>, HashMap<EntryIndex, usize>) {
    let bindings: Vec<_> = journal
        .entries()
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| {
            entry.application.map(|application| (EntryIndex::new(index), application))
        })
        .collect();
    let places = bindings.iter().enumerate().map(|(place, &(entry, _))| (entry, place)).collect();
    (bindings, places)
}

/// The variable of the binding at place `bound`, seen from inside
/// `depth` binders of which the binding at `outermost` is the first.
fn variable(store: &mut TermStore, depth: usize, outermost: usize, bound: usize) -> TermId {
    let index = u32::try_from(outermost + depth - 1 - bound).expect("fewer than 2^32 bindings");
    store.var(Index::new(index))
}

impl Unpacker {
    /// At most how many nodes the term of the run takes: the nodes of
    /// its recipes and bindings, and those of every distinct component,
    /// value and weights it holds, counted once each.
    ///
    /// # Errors
    ///
    /// Fails if a component is missing from the library, or a source
    /// cannot measure weights the run read.
    pub fn chain_nodes(
        &mut self,
        journal: &Journal,
        library: &Library,
        weights: &dyn WeightSource,
    ) -> Result<u64, UnpackError> {
        let (bindings, _) = bindings(journal);
        let mut nodes = bindings.len() as u64 + 2;
        let (mut components, mut values, mut seen_weights) =
            (HashMap::new(), HashMap::new(), HashMap::new());
        for (_, application) in &bindings {
            // The binding's abstraction and application, then its recipe.
            nodes = nodes.saturating_add(2);
            for &node in journal.recipe(application) {
                let extra = match node {
                    RecipeNode::Apply { .. } => 1,
                    RecipeNode::Leaf(Leaf::Component(component)) => {
                        match components.entry(component) {
                            Slot::Occupied(_) => 0,
                            Slot::Vacant(slot) => {
                                *slot.insert(component_nodes(journal, component, library)?)
                            }
                        }
                    }
                    RecipeNode::Leaf(Leaf::Value(value)) => match values.entry(value) {
                        Slot::Occupied(_) => 0,
                        Slot::Vacant(slot) => *slot.insert(journal.value(value).nodes()),
                    },
                    RecipeNode::Leaf(Leaf::Weights(reference)) => {
                        match seen_weights.entry(reference) {
                            Slot::Occupied(_) => 0,
                            Slot::Vacant(slot) => *slot.insert(weights.nodes(reference)?),
                        }
                    }
                };
                nodes = nodes.saturating_add(extra);
            }
            nodes = nodes.saturating_add(journal.value(application.result).nodes());
        }
        Ok(nodes)
    }

    /// The term of the run: every application bound in order, a later one
    /// reading an earlier one's result through its variable, and at the
    /// end the tuple `λf. f v₀ v₁ …` of all the results, whose normal
    /// form is [`chain_result`](Self::chain_result).
    ///
    /// # Errors
    ///
    /// Fails, having built nothing, if the term may take more nodes than
    /// `limit`, and fails where [`unpack`](Self::unpack) does.
    pub fn chain(
        &mut self,
        journal: &Journal,
        library: &Library,
        weights: &dyn WeightSource,
        limit: NodeLimit,
    ) -> Result<Chain, UnpackError> {
        self.chain_at(journal, library, weights, limit, 0)
    }

    /// The term of the run after `beta_steps` beta-steps of its own
    /// strategy, which reduces one binding at a time, in order, to its
    /// normal form, and substitutes it: the bindings whose steps all come
    /// before are their results, substituted where they are read; the one
    /// the beta-step falls in is the term the machine reaches after the
    /// rest of the steps; the bindings after it are as they were. At no
    /// steps it is [`chain`](Self::chain), and from the sum of all the
    /// bindings' steps on, it is the result.
    ///
    /// # Errors
    ///
    /// Fails, having built nothing, if the term of the run may take more
    /// nodes than `limit` (the partly reduced binding is not counted, as
    /// its size is known only once it is built), if the cost of a binding
    /// before the beta-step is not known, and where
    /// [`unpack`](Self::unpack) and the machine do.
    pub fn chain_at(
        &mut self,
        journal: &Journal,
        library: &Library,
        weights: &dyn WeightSource,
        limit: NodeLimit,
        beta_steps: u64,
    ) -> Result<Chain, UnpackError> {
        let nodes = self.chain_nodes(journal, library, weights)?;
        if !limit.allows(nodes) {
            return Err(UnpackError::ChainTooLarge { nodes, limit });
        }
        let (bindings, places) = bindings(journal);
        let count = bindings.len();
        // The binding the beta-step falls in, and the steps taken in it.
        let (mut finished, mut inside) = (count, 0);
        let mut before = 0_u64;
        if beta_steps > 0 {
            for (place, &(entry, _)) in bindings.iter().enumerate() {
                let cost = journal.entry(entry).cost.ok_or(UnpackError::CostUnknown { entry })?;
                if beta_steps < before.saturating_add(cost.beta_steps) {
                    (finished, inside) = (place, beta_steps - before);
                    break;
                }
                before = before.saturating_add(cost.beta_steps);
            }
        } else {
            finished = 0;
        }
        let mut store = TermStore::new();
        let mut leaves = Leaves::default();
        // Each binding from `finished` on, under the binders of those
        // between: a value an earlier one of them made is read through
        // its variable, any other value is written out.
        let mut expressions = Vec::with_capacity(count - finished);
        for (place, &(_, application)) in bindings.iter().enumerate().skip(finished) {
            let depth = place - finished;
            let mut substitute = |value, store: &mut TermStore| {
                let producer = journal.value(value).producer()?;
                let bound = *places.get(&producer)?;
                (finished <= bound && bound < place)
                    .then(|| variable(store, depth, finished, bound))
            };
            let expression = self.build(
                journal,
                &application,
                &mut store,
                library,
                weights,
                &mut leaves,
                &mut substitute,
            )?;
            expressions.push(expression);
        }
        if let Some(first) = expressions.first_mut().filter(|_| inside > 0) {
            let reduction = self.normalizer.normalize(
                &mut store,
                *first,
                Fuel::steps(inside),
                ReadBackLimit::UNLIMITED,
            )?;
            *first = match reduction.outcome {
                Outcome::Finished(normal_form) => normal_form,
                Outcome::OutOfFuel(mut machine) | Outcome::OutOfReadBack(mut machine) => {
                    machine.reduct(&mut store)?.term
                }
            };
        }
        // The tuple of the results, under the binders and the tuple's own.
        let open = count - finished;
        let function = store.var(Index::new(0));
        let mut arguments = Vec::with_capacity(count);
        for (place, &(_, application)) in bindings.iter().enumerate() {
            let argument = if place < finished {
                Self::value(journal, application.result, &mut store, &mut leaves)
            } else {
                variable(&mut store, open + 1, finished, place)
            };
            arguments.push(argument);
        }
        let tuple = store.app_many(function, arguments);
        let mut term = store.abs(tuple);
        for expression in expressions.into_iter().rev() {
            let body = store.abs(term);
            term = store.app(body, expression);
        }
        let bindings = bindings.into_iter().map(|(entry, _)| entry).collect();
        Ok(Chain { store, term, bindings, finished })
    }

    /// The normal form of the run's term in `store`: the tuple
    /// `λf. f r₀ r₁ …` of the results of every binding.
    pub fn chain_result(journal: &Journal, store: &mut TermStore) -> TermId {
        let (bindings, _) = bindings(journal);
        let function = store.var(Index::new(0));
        let mut leaves = Leaves::default();
        let arguments: Vec<TermId> = bindings
            .iter()
            .map(|&(_, application)| Self::value(journal, application.result, store, &mut leaves))
            .collect();
        let tuple = store.app_many(function, arguments);
        store.abs(tuple)
    }
}

/// The number of distinct nodes of `component`'s term in the library.
fn component_nodes(
    journal: &Journal,
    component: ComponentId,
    library: &Library,
) -> Result<u64, UnpackError> {
    let record = journal.component(component);
    let term = library
        .lookup(&record.name)
        .ok_or_else(|| UnpackError::UnknownComponent { name: record.name.clone() })?;
    let mut seen = lambda_term::TermTable::new();
    lambda_term::traversal::tabulate(library.store(), term, &mut seen, |_, _| ());
    Ok(seen.len() as u64)
}
