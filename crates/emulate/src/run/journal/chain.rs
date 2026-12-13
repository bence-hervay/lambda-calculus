//! The whole run as one term: the applications the run made, those no
//! descent encloses, bound one after another,
//! `(λv₀. (λv₁. … (λf. f v₀ v₁ …) eₙ₋₁ …) e₁) e₀`, each `eₖ` reading the
//! results of the bindings before it through their variables.
//!
//! Reduced whole, the chain can cost fewer beta-steps than its bindings
//! reduced one at a time, as the machine shares between bindings work
//! that each repeats alone. Its beta-time, what
//! [`chain_at`](Unpacker::chain_at) counts, is that of the bindings
//! reduced alone, one after another.

use std::collections::{HashMap, HashSet};

use lambda_reduce::{Fuel, Outcome, ReadBackLimit};
use lambda_term::{Index, NodeLimit, TermId, TermStore};

use super::Journal;
use super::entry::{Argument, EntryIndex};
use super::unpack::{Sources, UnpackError, Unpacker};

/// The term of a run, at the start or at some beta-step of it.
#[derive(Debug)]
pub struct Chain {
    /// The store that holds it.
    pub store: TermStore,
    /// The term.
    pub term: TermId,
    /// The entries it binds, in order.
    pub bindings: Vec<EntryIndex>,
    /// How many of them are reduced and substituted: all those before
    /// the beta-step asked for.
    pub finished: usize,
}

/// The entries the run's term binds: the finished applications no descent
/// encloses, in order.
fn bindings(journal: &Journal) -> Vec<EntryIndex> {
    (0..journal.len())
        .map(EntryIndex::new)
        .filter(|&entry| {
            let entry = journal.entry(entry);
            entry.parent.is_none() && entry.result.is_some()
        })
        .collect()
}

/// The variable of the binding at place `bound`, seen from inside
/// `depth` binders of which the binding at `outermost` is the first.
fn variable(store: &mut TermStore, depth: usize, outermost: usize, bound: usize) -> TermId {
    let index = u32::try_from(outermost + depth - 1 - bound).expect("fewer than 2^32 bindings");
    store.var(Index::new(index))
}

impl Unpacker {
    /// At least how many nodes the term of the run takes, before its
    /// constants: its bindings and its tuple, every distinct component
    /// once, and every distinct value and entry of a kept list it holds
    /// but those it reads through the variable of an earlier binding.
    ///
    /// # Errors
    ///
    /// Fails if a component is missing from the library, or an argument
    /// names the result of an application that has none.
    pub fn chain_nodes(&self, sources: Sources<'_, '_>) -> Result<u64, UnpackError> {
        let Sources { journal, library, .. } = sources;
        let bindings = bindings(journal);
        let places: HashMap<EntryIndex, usize> =
            bindings.iter().enumerate().map(|(place, &entry)| (entry, place)).collect();
        let mut nodes = 2 * bindings.len() as u64 + bindings.len() as u64 + 2;
        let (mut components, mut values) = (HashSet::new(), HashSet::new());
        let value_nodes = |value, values: &mut HashSet<_>| {
            if values.insert(value) { journal.value(value).nodes() } else { 0 }
        };
        for (place, &binding) in bindings.iter().enumerate() {
            // A value an earlier binding made is a variable, counted below.
            let read = |value, values: &mut HashSet<_>| {
                let producer = journal.value(value).producer();
                match producer.and_then(|producer| places.get(&producer)) {
                    Some(&bound) if bound < place => 0,
                    _ => value_nodes(value, values),
                }
            };
            let entry = journal.entry(binding);
            if components.insert(entry.component) {
                let name = journal.component(entry.component).name;
                let term = library.lookup(name).ok_or(UnpackError::UnknownComponent { name })?;
                let mut seen = lambda_term::TermTable::new();
                lambda_term::traversal::tabulate(library.store(), term, &mut seen, |_, _| ());
                nodes = nodes.saturating_add(seen.len() as u64);
            }
            for argument in journal.arguments(entry) {
                let extra = match *argument {
                    Argument::Value(value) => read(value, &mut values),
                    Argument::Result(earlier) => {
                        let result = journal.entry(earlier).result;
                        let value = result.ok_or(UnpackError::NoResult { entry: earlier })?;
                        read(value, &mut values)
                    }
                    Argument::Kept { list, length } => {
                        let (_, entries) = journal.kept(list);
                        entries[..length as usize]
                            .iter()
                            .map(|&value| value_nodes(value, &mut values))
                            .fold(0_u64, u64::saturating_add)
                    }
                    Argument::Entry { list, entry } => {
                        let (_, entries) = journal.kept(list);
                        value_nodes(entries[entry as usize], &mut values)
                    }
                    Argument::Constant(_) | Argument::Built(_) | Argument::Row { .. } => 0,
                };
                nodes = nodes.saturating_add(extra).saturating_add(1);
            }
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
    /// Fails where [`chain_at`](Self::chain_at) does.
    pub fn chain(
        &mut self,
        sources: Sources<'_, '_>,
        limit: NodeLimit,
    ) -> Result<Chain, UnpackError> {
        self.chain_at(sources, limit, 0)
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
    /// A binding's steps are what it costs reduced alone: as recorded once
    /// it has been [checked](Self::check), or as the run paid if the run
    /// reduced it, each of the run's reductions being of one application
    /// on its own.
    ///
    /// # Errors
    ///
    /// Fails, having built nothing, if what [`chain_nodes`](Self::chain_nodes)
    /// counts passes `limit`, and, having built at most one binding past
    /// it, if the constants the bindings hold take the store past it; if
    /// the cost of a binding before the beta-step is not known; and where
    /// [`unpack`](Self::unpack) and the machine do.
    pub fn chain_at(
        &mut self,
        sources: Sources<'_, '_>,
        limit: NodeLimit,
        beta_steps: u64,
    ) -> Result<Chain, UnpackError> {
        let nodes = self.chain_nodes(sources)?;
        if !limit.allows(nodes) {
            return Err(UnpackError::ChainTooLarge { nodes, limit });
        }
        let journal = sources.journal;
        let bindings = bindings(journal);
        let places: HashMap<EntryIndex, usize> =
            bindings.iter().enumerate().map(|(place, &entry)| (entry, place)).collect();
        let count = bindings.len();
        // The binding the beta-step falls in, and the steps taken in it.
        let (mut finished, mut inside) = (count, 0);
        if beta_steps == 0 {
            finished = 0;
        } else {
            let mut before = 0_u64;
            for (place, &entry) in bindings.iter().enumerate() {
                let recorded = journal.entry(entry);
                let cost = recorded
                    .cost_alone
                    .or(recorded.cost_in_run)
                    .ok_or(UnpackError::CostUnknown { entry })?;
                if beta_steps < before.saturating_add(cost.beta_steps) {
                    (finished, inside) = (place, beta_steps - before);
                    break;
                }
                before = before.saturating_add(cost.beta_steps);
            }
        }
        let mut store = TermStore::new();
        // Each binding from `finished` on, under the binders of those
        // between: a value an earlier one of them made is read through
        // its variable, any other value is written out.
        let mut expressions = Vec::with_capacity(count - finished);
        for (place, &entry) in bindings.iter().enumerate().skip(finished) {
            let depth = place - finished;
            let mut substitute = |value, store: &mut TermStore| {
                let producer = journal.value(value).producer()?;
                let bound = *places.get(&producer)?;
                (finished <= bound && bound < place)
                    .then(|| variable(store, depth, finished, bound))
            };
            expressions.push(self.build(sources, entry, &mut store, &mut substitute)?);
            let nodes = store.len() as u64;
            if !limit.allows(nodes) {
                return Err(UnpackError::ChainTooLarge { nodes, limit });
            }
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
                    machine.shared_form(&mut store, limit)?.term()
                }
            };
        }
        // The tuple of the results, under the binders and the tuple's own.
        let open = count - finished;
        let function = store.var(Index::new(0));
        let mut arguments = Vec::with_capacity(count);
        for (place, &entry) in bindings.iter().enumerate() {
            let argument = if place < finished {
                let result = journal.entry(entry).result.expect("a binding has finished");
                journal.value(result).term(&mut store)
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
        Ok(Chain { store, term, bindings, finished })
    }

    /// The normal form of the run's term in `store`: the tuple
    /// `λf. f r₀ r₁ …` of the results of every binding.
    pub fn chain_result(journal: &Journal, store: &mut TermStore) -> TermId {
        let function = store.var(Index::new(0));
        let arguments: Vec<TermId> = bindings(journal)
            .into_iter()
            .map(|entry| {
                let result = journal.entry(entry).result.expect("a binding has finished");
                journal.value(result).term(store)
            })
            .collect();
        let tuple = store.app_many(function, arguments);
        store.abs(tuple)
    }
}
