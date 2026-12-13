//! The specification, on small terms, on a stack of its own.
//!
//! `lambda_reduce::specification` is the textbook definition: plain
//! recursion over trees, written to be obviously right and defined for
//! small terms only. It recurses on the host stack as deep as a term is
//! high and copies the whole tree at every step, so it is not handed
//! whatever a user types. Here it runs
//!
//! * only on terms of at most [`NODE_LIMIT`] nodes whose free variables
//!   reach at most [`FREE_DEPTH_LIMIT`] binders out, which is checked on
//!   the term as it is stored before any tree is built, and again on the
//!   tree after every step: a term that grows past the limit ends the run
//!   at the last term within it, as running out of fuel does;
//! * on a thread of its own whose stack is sized for trees of that many
//!   nodes, so that neither the build profile nor the stack of the caller
//!   decides whether the recursion fits.
//!
//! The thread works on trees alone. The terms it reaches cross to the
//! caller's thread through a channel and are put into the store there.

use std::sync::mpsc::{self, SyncSender};
use std::thread;

use lambda_reduce::specification;
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore, TermTree};

use super::{Ending, Fuel, Looks, Metrics, Observation, Plan, Run, SpecificationMetrics};
use crate::error::Error;

/// The largest tree, in nodes, the specification is run on.
///
/// One step on a tree of `n` nodes can produce one of up to `n²/4`, which
/// is built before it can be measured: a million nodes at this limit.
pub const NODE_LIMIT: u64 = 2_000;

/// The furthest a free variable of the term may reach. A step renumbers
/// free variables by the binders it moves them under, which the textbook
/// shift does without a check; below this bound no index can leave the
/// range of indices on a tree within [`NODE_LIMIT`].
pub const FREE_DEPTH_LIMIT: u32 = 1 << 30;

/// The stack of the thread the specification runs on. The recursion is
/// never deeper than three times the height of a tree within
/// [`NODE_LIMIT`]; this leaves each of those frames ten kilobytes. Stack
/// that is not used is not committed.
const STACK_BYTES: usize = 64 << 20;

/// Why the worker stopped.
enum Stop {
    /// The term is in normal form.
    Finished,
    /// The fuel ran out with a redex left.
    OutOfFuel,
    /// The next term has this many nodes, more than [`NODE_LIMIT`].
    Outgrown { nodes: u64 },
}

/// What the worker tells the thread that started it.
enum Message {
    /// The term after so many beta-steps, for whoever watches.
    Reached { beta_steps: u64, tree: TermTree },
    /// The last term within the limits, and why the run ended there.
    Ended { beta_steps: u64, tree: TermTree, stop: Stop },
}

/// Runs the specification on `term`, in normal order.
pub(super) fn run(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    mut plan: Option<Plan<'_>>,
) -> Result<Run, Error> {
    let nodes = measure(store, term).tree_nodes;
    if nodes > NODE_LIMIT {
        return Err(Error::SpecificationRefused {
            what: "nodes",
            actual: nodes,
            limit: NODE_LIMIT,
        });
    }
    let free_depth = store.free_depth(term).get();
    if free_depth > FREE_DEPTH_LIMIT {
        return Err(Error::SpecificationRefused {
            what: "free variables",
            actual: u64::from(free_depth),
            limit: u64::from(FREE_DEPTH_LIMIT),
        });
    }
    let tree = store.extract_tree(term);
    if let Some(Plan { observer, .. }) = &mut plan {
        observer.observe(store, &Observation { beta_steps: 0, term, redex: None })?;
    }
    let looks = plan.as_ref().map(|plan| plan.looks.clone());

    thread::scope(|scope| {
        // One message in flight: the worker does not run ahead of whoever
        // watches, and stops with them.
        let (sender, receiver) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("specification".to_owned())
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, move || work(tree, fuel, looks.as_ref(), &sender))
            .map_err(Error::SpecificationUnavailable)?;
        let mut shown = 0;
        for message in &receiver {
            match message {
                Message::Reached { beta_steps, tree } => {
                    if let Some(Plan { observer, .. }) = &mut plan {
                        let term = store.insert_tree(&tree);
                        observer.observe(store, &Observation { beta_steps, term, redex: None })?;
                        shown = beta_steps;
                    }
                }
                Message::Ended { beta_steps, tree, stop } => {
                    let term = store.insert_tree(&tree);
                    if let Some(Plan { observer, .. }) = &mut plan {
                        if beta_steps > shown {
                            let observation = Observation { beta_steps, term, redex: None };
                            observer.observe(store, &observation)?;
                        }
                    }
                    let ending = match stop {
                        Stop::Finished => Ending::Finished,
                        Stop::OutOfFuel => Ending::OutOfFuel,
                        Stop::Outgrown { nodes } => Ending::Outgrown { nodes, limit: NODE_LIMIT },
                    };
                    let metrics = Metrics::Specification(SpecificationMetrics { beta_steps });
                    return Ok(Run { term, ending, metrics });
                }
            }
        }
        // The channel closed without a last message: the worker did not
        // return in the ordinary way. Let its panic be this thread's.
        match worker.join() {
            Err(panic) => std::panic::resume_unwind(panic),
            Ok(()) => unreachable!("the worker ends with a last message"),
        }
    })
}

/// Reduces `tree` step by step and reports through `sender`. Returns early
/// if nobody listens any more.
fn work(tree: TermTree, fuel: Fuel, looks: Option<&Looks>, sender: &SyncSender<Message>) {
    let mut current = tree;
    let mut beta_steps: u64 = 0;
    let mut look = looks.and_then(|looks| looks.next_after(beta_steps));
    let stop = loop {
        if beta_steps == fuel.get() {
            break if specification::is_normal(&current) {
                Stop::Finished
            } else {
                Stop::OutOfFuel
            };
        }
        let Some(next) = specification::step(&current) else {
            break Stop::Finished;
        };
        let nodes = next.size() as u64;
        if nodes > NODE_LIMIT {
            break Stop::Outgrown { nodes };
        }
        current = next;
        beta_steps += 1;
        if look == Some(beta_steps) {
            look = looks.and_then(|looks| looks.next_after(beta_steps));
            let reached = Message::Reached { beta_steps, tree: current.clone() };
            if sender.send(reached).is_err() {
                return;
            }
        }
    };
    // Nobody listening is no failure of the worker.
    let _ = sender.send(Message::Ended { beta_steps, tree: current, stop });
}
